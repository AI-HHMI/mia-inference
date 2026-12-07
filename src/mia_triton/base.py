"""Base class for Triton Python-backend models that map a 3D volume to a dense prediction.

A model in `model_repository/<name>/1/model.py` subclasses `DenseVolumeModel` and only
defines `output_name` and `postprocess()`. Loading, input validation, device placement,
bf16 autocast and error handling live here.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
import triton_python_backend_utils as pb_utils

from .network import load_network


class DenseVolumeModel:
    #: Name of the single output tensor, as declared in the model's config.pbtxt.
    output_name: str = ""

    def postprocess(self, logits: torch.Tensor, requested: set) -> "torch.Tensor | dict":
        """Turn (B, C, X, Y, Z) logits into the output tensor (still on the device), or into a
        dict {output name: tensor} for models with several outputs. `requested` holds the output
        names the client asked for, so a model can skip computing the others."""
        raise NotImplementedError

    # --- Triton interface -------------------------------------------------------------

    def initialize(self, args: dict) -> None:
        self.logger = pb_utils.Logger
        self.model_name = args["model_name"]
        model_config = json.loads(args["model_config"])
        self.parameters = {
            k: v["string_value"] for k, v in model_config.get("parameters", {}).items()
        }

        device_id = args.get("model_instance_device_id", "0")
        use_cuda = args.get("model_instance_kind") == "GPU" and torch.cuda.is_available()
        self.device = torch.device(f"cuda:{device_id}" if use_cuda else "cpu")

        self.size_multiple = int(self.parameters.get("size_multiple", "8"))

        # Weights live in <MODEL_WEIGHTS_ROOT>/<model name>/ unless config.pbtxt overrides it.
        weights_root = Path(os.environ.get("MODEL_WEIGHTS_ROOT", "/weights"))
        weights_dir = Path(self.parameters.get("weights_dir") or weights_root / self.model_name)

        revision = self._check_revision(weights_dir)
        self.net, self.config = load_network(weights_dir, self.device)
        self.logger.log_info(f"{self.model_name}: loaded {weights_dir} ({revision}) on {self.device}")

    def execute(self, requests):
        responses = []
        for request in requests:
            x = out = None
            try:
                x = self._read_input(request)
                requested = set(request.requested_output_names()) or {self.output_name}
                with torch.inference_mode(), torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    out = self.postprocess(self.net(x), requested)
                if not isinstance(out, dict):
                    out = {self.output_name: out}
                tensors = [pb_utils.Tensor(name, t.cpu().numpy()) for name, t in out.items() if name in requested]
                responses.append(pb_utils.InferenceResponse(output_tensors=tensors))
            except Exception as exc:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
                )
            finally:
                # Drop this request's tensors and hand the cached blocks back to the driver,
                # so the next large (e.g. 256³) request starts from a clean pool instead of
                # failing on fragmentation.
                del x, out
                if self.device.type == "cuda":
                    with torch.cuda.device(self.device):
                        torch.cuda.empty_cache()
        return responses

    def finalize(self) -> None:
        if hasattr(self, "net"):
            del self.net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- helpers ----------------------------------------------------------------------

    def _check_revision(self, weights_dir: Path) -> str:
        """Refuse weights from another Hugging Face commit than config.pbtxt's hf_revision.
        scripts/download_weights.py records the commit in <weights_dir>/REVISION."""
        pinned = self.parameters.get("hf_revision")
        marker = weights_dir / "REVISION"
        found = marker.read_text().strip() if marker.is_file() else None
        if pinned and found and found != pinned:
            raise RuntimeError(
                f"{self.model_name}: weights in {weights_dir} are from commit {found[:7]}, but "
                f"config.pbtxt pins {pinned[:7]}. Run scripts/download_weights.py to update them."
            )
        if pinned and not found:
            self.logger.log_warn(
                f"{self.model_name}: {marker} is missing, so the weights' commit can't be checked "
                f"against the pinned {pinned[:7]}. Run scripts/download_weights.py to record it."
            )
        return f"revision {found[:7]}" if found else "revision unknown"

    def _read_input(self, request) -> torch.Tensor:
        arr = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
        if arr.ndim != 5 or arr.shape[1] != 1:
            raise ValueError(f"Expected input shape (B, 1, X, Y, Z), got {tuple(arr.shape)}")
        m = self.size_multiple
        if any(s <= 0 or s % m != 0 for s in arr.shape[2:]):
            raise ValueError(
                f"Spatial dims (X, Y, Z) must be positive multiples of {m}, got {arr.shape[2:]}"
            )
        # Copy out of Triton's read-only shared-memory view before moving to the GPU.
        return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(
            self.device, non_blocking=True
        )
