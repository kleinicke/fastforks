"""DRCT's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (the `network_g` section of the test options)."""

    scale: int  # 4
    embed_dim: int  # 180
    heads: tuple[int, ...]  # attention heads per residual dense group (6 groups: DRCT, 12: DRCT-L)
    img_size: int  # training patch size (the size of the stored attention masks)
    key: str  # checkpoint key ("params_ema")
    window: int  # 16: attention window (all released models)
