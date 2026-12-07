"""ai-hhmi/lmd-vitl-p8-cellmap-lvd: CellMap semantic segmentation (75 classes)."""

import torch

from mia_triton.base import DenseVolumeModel


class TritonPythonModel(DenseVolumeModel):
    output_name = "labels"

    def postprocess(self, logits: torch.Tensor, requested: set) -> dict:
        out = {}
        if "labels" in requested:
            # Argmax directly in bf16 avoids allocating a 4.8 GB fp32 logits buffer at 256^3.
            out["labels"] = logits.argmax(dim=1).to(torch.uint8)
        if requested & {"top_classes", "top_probs"}:
            # The k most likely classes and their softmax probabilities, so that clients can
            # average overlapping tiles (all 75 probabilities would be 2.5 GB per 256^3 tile).
            k = int(self.parameters.get("top_k", "3"))
            values, classes = logits.topk(k, dim=1)  # (B, k, X, Y, Z), most likely first
            # p = exp(logit - logsumexp over all classes); logsumexp in slabs along X keeps the
            # fp32 copy small (~0.6 GB per slab at 256^3).
            lse = torch.empty((logits.shape[0], *logits.shape[2:]), device=logits.device)
            for s in range(0, logits.shape[2], 32):
                lse[:, s:s + 32] = torch.logsumexp(logits[:, :, s:s + 32].float(), dim=1)
            probs = torch.exp(values.float() - lse.unsqueeze(1))
            out["top_classes"] = classes.to(torch.uint8)
            out["top_probs"] = (probs * 255).round().to(torch.uint8)
        return out
