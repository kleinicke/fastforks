"""DAT's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (the `network_g` section of the test options)."""

    scale: int  # 4
    embed_dim: int  # 180 (DAT, DAT-2) or 60 (DAT-light)
    depths: tuple[int, ...]  # blocks per residual group
    heads: tuple[int, ...]  # attention heads per residual group
    split: tuple[int, int]  # rectangle window (8, 32)
    expansion: float  # feed-forward hidden / embed_dim
    resi: str  # residual group conv: "1conv" or "3conv"
    upsampler: str  # "pixelshuffle" or "pixelshuffledirect" (DAT-light)
    img_size: int  # training patch size (the size of the masks upstream registers)
    key: str  # checkpoint key ("params")
