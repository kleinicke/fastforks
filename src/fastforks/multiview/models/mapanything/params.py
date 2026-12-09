"""MapAnything's load options and network size (read without PyTorch: the MLX and PyTorch runners share them)."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = 14  # fixed: the DINOv2 ViT-g patch size


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (rounded to a multiple of 14)
    stream: bool = False


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides multiples of 14."""
    f = long_side / max(h, w)
    hn, wn = (max(PATCH, round(v * f / PATCH) * PATCH) for v in (h, w))
    return hn, wn
