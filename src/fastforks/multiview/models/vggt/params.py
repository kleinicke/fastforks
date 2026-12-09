"""VGGT's load options and network size (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = 14  # fixed: the ViT patch size


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides rounded to multiples of 14)
    stream: bool = False


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides multiples of 14."""
    s = long_side / max(h, w)
    return (max(PATCH, round(h * s / PATCH) * PATCH), max(PATCH, round(w * s / PATCH) * PATCH))
