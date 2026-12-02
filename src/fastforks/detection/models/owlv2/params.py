"""OWLv2's parameters and constants (torch-free: the NumPy runner reads them without importing transformers)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CONTEXT", "MEAN", "QUICK_GELU", "SILU", "STD", "TEXT_CACHE", "Params"]

MEAN = (0.48145466, 0.4578275, 0.40821073)  # fixed: OpenAI CLIP normalisation (the image processor's)
STD = (0.26862954, 0.26130258, 0.27577711)  # fixed: OpenAI CLIP normalisation
CONTEXT = 16  # fixed: the processor's text max_length (OWL-ViT / OWLv2 position table)
QUICK_GELU = 1.702  # fixed: QuickGELU(x) = x * sigmoid(1.702 x) = SiLU(1.702 x) / 1.702
SILU = 3  # fixed: fused-GEMM epilogue code of SiLU (`fastforks._optimize.conv_ops`)
TEXT_CACHE = 8  # fixed: cache policy, query lists whose text embeddings are kept


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    arch: str  # transformers class
    score_threshold: float
    max_detections: int
    cuda_graphs: bool
