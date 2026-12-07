"""ai-hhmi/lmd-vitl-p8-affinity-lvd: neuron affinities (6 offsets) for 8 nm EM / ExM."""

import torch

from mia_triton.base import DenseVolumeModel


class TritonPythonModel(DenseVolumeModel):
    output_name = "affinities"

    def postprocess(self, logits: torch.Tensor, requested: set) -> torch.Tensor:
        # P(voxel and voxel + offset belong to the same object), one channel per offset in
        # the weights' config.json "offsets". FP16 halves the response size (~200 MB at 256^3).
        return torch.sigmoid(logits.float()).to(torch.float16)
