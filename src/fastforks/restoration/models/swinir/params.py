"""SwinIR's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (`main_test_swinir.py` `define_model`)."""

    scale: int  # 4 or 2
    embed_dim: int  # 180 (M) or 240 (L)
    depths: tuple[int, ...]  # Swin layers per residual group
    heads: tuple[int, ...]  # attention heads per residual group
    upsampler: str  # "pixelshuffle" (classical) or "nearest+conv" (real-world)
    resi_connection: str  # "1conv" or "3conv" (L)
    img_size: int  # training patch size (the size of the stored attention masks)
    key: str  # checkpoint key: "params" or "params_ema"
    window: int  # 8: attention window (all released models)
