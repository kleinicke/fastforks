"""GFPGAN's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` (`GFPGANer`'s clean v1.3 / v1.4 network)."""

    scale: int  # 1: the restored face has the input's size
    size: int  # 512: the aligned face crop (out_size)
    key: str  # checkpoint key ("params_ema")
    cuda_graphs: bool  # kernels: replay the network from a CUDA graph
