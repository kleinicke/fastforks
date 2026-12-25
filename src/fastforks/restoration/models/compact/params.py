"""Compact's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + the load option `denoise`."""

    scale: int  # pixel-shuffle factor of the last conv
    num_feat: int  # feature channels
    num_conv: int  # 3 x 3 convs between the first and the last
    denoise: float  # weight of realesr-general-x4v3 in its mix with realesr-general-wdn-x4v3 (upstream's -dn)
