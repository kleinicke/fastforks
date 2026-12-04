"""MobileSAM's per-variant parameters (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Card `[params]`."""

    image_size: int  # encoder input side and the prompt frame (longest image side, padded to a square)
    cuda_graphs: bool  # kernels: replay CUDA graphs of the image encoder and the prompt decode (option)
