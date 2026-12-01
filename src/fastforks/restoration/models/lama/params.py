"""LaMa's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    scale: int  # 1: inpainting keeps the size
    cuda_graphs: bool  # kernels: replay the network from a CUDA graph
