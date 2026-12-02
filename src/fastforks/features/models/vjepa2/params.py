"""V-JEPA 2 variant `params` (torch-free: the MLX runner reads it without importing PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    hidden: int
    depth: int
    heads: int
    mlp: int  # MLP width
