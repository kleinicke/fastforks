"""EfficientViT-SAM's per-variant parameters (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    image_size: int  # SAM's prompt frame (longest image side for prompt coordinates and mask upsampling)
    arch: str  # key of `ARCHS`
    input_size: int  # encoder input side (longest image side, padded to a square)
    cuda_graphs: bool  # kernels: replay CUDA graphs of the image encoder and the prompt decode (option)
