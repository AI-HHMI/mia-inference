"""DINOv3 ViT encoder + UNETR head, the architecture shared by the ai-hhmi `lmd-vitl-p8-*` models."""

import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

# Add mia-train/src without installing it: its top-level packages (`models`, `layers`, ...)
# have generic names that would shadow other packages.
MIA_TRAIN_SRC = os.environ.get("MIA_TRAIN_SRC", "/opt/mia-train/src")
if MIA_TRAIN_SRC not in sys.path:
    sys.path.insert(0, MIA_TRAIN_SRC)

from layers.common.dense_heads import UNETRHead  # noqa: E402
from models.dinov3_vit3d import DinoVisionTransformer3D  # noqa: E402


class UNETRNet(torch.nn.Module):
    """(B, 1, X, Y, Z) float32 in [0, 1] -> (B, C, X, Y, Z) logits, C = config["head"] out_channels."""

    def __init__(self, config: dict):
        super().__init__()
        self.encoder = DinoVisionTransformer3D(**config["model"]["kwargs"])
        self.decoder_out = UNETRHead(**config["head"]["kwargs"])
        self.skip_layers = config["skip_layers"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.encoder.get_intermediate_layers(x, n=self.skip_layers, reshape=True)
        return self.decoder_out(list(maps), x)


def load_network(weights_dir: Path, device: torch.device) -> tuple[UNETRNet, dict]:
    """Build the network from `config.json` and load `model.safetensors` from `weights_dir`."""
    config_path = weights_dir / "config.json"
    weights_path = weights_dir / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Expected config.json and model.safetensors in {weights_dir}. "
            "Run scripts/download_weights.py or mount the weights volume."
        )

    config = json.loads(config_path.read_text())
    net = UNETRNet(config)
    net.load_state_dict(load_file(str(weights_path), device="cpu"))
    return net.to(device).eval(), config
