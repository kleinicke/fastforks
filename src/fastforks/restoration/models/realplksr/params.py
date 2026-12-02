"""RealPLKSR's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    scale: int  # pixel-shuffle factor
    dim: int  # feature channels
    n_blocks: int  # PLK blocks
    kernel_size: int  # the partial large-kernel conv
    split_ratio: float  # share of the channels the large kernel convolves
    use_ea: bool  # element-wise attention in each block
