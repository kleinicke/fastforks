"""Restormer's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (the test options' `network_g`)."""

    scale: int  # 1
    dim: int  # 48: channels at full resolution
    blocks: tuple[int, ...]  # transformer blocks per level (the last: the latent level)
    refinement: int  # refinement blocks at full resolution
    heads: tuple[int, ...]  # attention heads per level
    ffn: float  # 2.66: GDFN expansion factor
    norm: str  # "WithBias" or "BiasFree" (real denoising)
    key: str  # checkpoint key ("params")
    multiple: int  # 8: the test scripts' reflect padding
    cuda_graphs: bool
