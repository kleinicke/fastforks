"""EdgeTAM's parameters (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Card `[params]`."""

    image_size: int  # square encoder input side
    arch: str  # timm RepViT architecture of the image encoder
    library: str  # the library that builds the trunk (timm)
    cuda_graphs: bool  # kernels: replay the prompt decoder on CUDA
