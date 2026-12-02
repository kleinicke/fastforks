"""HAT's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (the `network_g` section of the test options)."""

    scale: int  # 4
    embed_dim: int  # 180 (HAT) or 144 (HAT-S)
    depths: tuple[int, ...]  # hybrid attention blocks per residual group
    heads: tuple[int, ...]  # attention heads per residual group
    compress_ratio: int  # channel attention block: conv to embed_dim // compress_ratio channels
    squeeze_factor: int  # channel attention squeeze
    img_size: int  # training patch size
    key: str  # checkpoint key ("params_ema")
    window: int  # 16: attention window (all released models)
