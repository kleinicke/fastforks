"""NAFNet's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` (the test options' `network_g`)."""

    scale: int  # 1
    width: int  # channels at full resolution
    enc_blocks: tuple[int, ...]  # NAFBlocks per encoder level
    middle_blocks: int
    dec_blocks: tuple[int, ...]  # NAFBlocks per decoder level (deepest first)
    key: str  # checkpoint key ("params")
    tlc: int  # training patch size of `NAFNetLocal` (local channel attention, window 1.5 x); 0: `NAFNet` (global)
    cuda_graphs: bool
