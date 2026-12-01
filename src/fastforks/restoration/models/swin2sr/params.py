"""Swin2SR's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (`main_test_swin2sr.py` `define_model`)."""

    scale: int  # 4 or 2
    embed_dim: int  # 180
    depths: tuple[int, ...]  # Swin V2 layers per residual group
    heads: tuple[int, ...]  # attention heads per residual group
    upsampler: str  # "pixelshuffle" (classical) or "nearest+conv" (real-world)
    resi_connection: str  # "1conv" (released models) or "3conv"
    img_size: int  # training patch size (the size of the stored attention masks)
    window: int  # 8: attention window (all released models)
