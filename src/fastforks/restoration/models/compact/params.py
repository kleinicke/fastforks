"""Compact's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    scale: int  # pixel-shuffle factor of the last conv
    num_feat: int  # feature channels
    num_conv: int  # 3 x 3 convs between the first and the last
