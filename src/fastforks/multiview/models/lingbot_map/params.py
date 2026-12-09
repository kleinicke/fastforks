"""LingBot-Map's load options (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides rounded to multiples of 14)
    scale_frames: int  # first views processed together; every later view attends to them
    window: int  # KV-cache window in frames (older frames keep only their 6 special tokens)
    stream: bool = False  # transfer aggregator weights for each causal view group
