"""SPAN's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    scale: int  # 4 or 2
    channels: int  # feature channels (48 in the release models)
    norm: bool = True  # subtract the DIV2K mean and multiply by 255 (neosr trains without: a `no_norm` key)
