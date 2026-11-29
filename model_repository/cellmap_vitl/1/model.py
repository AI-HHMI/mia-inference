import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from safetensors.torch import load_file

# Add mia-train/src without installing it (avoids shadowing top-level package names).
MIA_TRAIN_SRC = os.environ.get("MIA_TRAIN_SRC", "/opt/mia-train/src")
if MIA_TRAIN_SRC not in sys.path:
    sys.path.insert(0, MIA_TRAIN_SRC)

from layers.common.dense_heads import UNETRHead
from models.dinov3_vit3d import DinoVisionTransformer3D


class SemanticNet(torch.nn.Module):
    """(B, 1, X, Y, Z) float32 in [0, 1] -> (B, 75, X, Y, Z) logits."""

    def __init__(self, config: dict):
        super().__init__()
        self.encoder = DinoVisionTransformer3D(**config["model"]["kwargs"])
        self.decoder_out = UNETRHead(**config["head"]["kwargs"])
        self.skip_layers = config["skip_layers"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.encoder.get_intermediate_layers(x, n=self.skip_layers, reshape=True)
        return self.decoder_out(list(maps), x)


class TritonPythonModel:
    def initialize(self, args: dict) -> None:
        device_id = args.get("model_instance_device_id", "0")
        use_cuda = args.get("model_instance_kind") == "GPU" and torch.cuda.is_available()
        self.device = torch.device(f"cuda:{device_id}" if use_cuda else "cpu")

        weights_dir = Path(os.environ.get("MODEL_WEIGHTS_DIR", "/weights"))
        config_path = weights_dir / "config.json"
        weights_path = weights_dir / "model.safetensors"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Expected config.json and model.safetensors in {weights_dir}. "
                "Mount the model weights volume or set MODEL_WEIGHTS_DIR."
            )

        config = json.loads(config_path.read_text())
        self.net = SemanticNet(config)
        self.net.load_state_dict(load_file(str(weights_path), device="cpu"))
        self.net.to(self.device).eval()

    def execute(self, requests):
        responses = []
        use_autocast = self.device.type == "cuda"

        for request in requests:
            try:
                inp = pb_utils.get_input_tensor_by_name(request, "image")
                arr = inp.as_numpy()

                if arr.ndim != 5 or arr.shape[1] != 1:
                    raise ValueError(
                        f"Expected input shape (B, 1, X, Y, Z), got {tuple(arr.shape)}"
                    )
                if any(s <= 0 or s % 8 != 0 for s in arr.shape[2:]):
                    raise ValueError(
                        f"Spatial dims (X, Y, Z) must be positive multiples of 8, got {arr.shape[2:]}"
                    )

                # Copy out of Triton's read-only shared-memory view before transferring to GPU.
                x = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(
                    self.device, non_blocking=True
                )

                with torch.inference_mode(), torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_autocast,
                ):
                    logits = self.net(x)
                    # Argmax directly in bf16 avoids allocating a 4.8 GB fp32 logits buffer at 256^3.
                    labels = logits.argmax(dim=1).to(torch.uint8)

                out_tensor = pb_utils.Tensor("labels", labels.cpu().numpy())
                responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))
            except Exception as exc:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
                )

        return responses

    def finalize(self) -> None:
        if hasattr(self, "net"):
            del self.net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
