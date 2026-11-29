"""ai-hhmi/lmd-vitl-p8-cellmap-lvd: CellMap semantic segmentation (75 classes)."""

import torch

from mia_triton.base import DenseVolumeModel


class TritonPythonModel(DenseVolumeModel):
    output_name = "labels"

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        # Argmax directly in bf16 avoids allocating a 4.8 GB fp32 logits buffer at 256^3.
        return logits.argmax(dim=1).to(torch.uint8)
