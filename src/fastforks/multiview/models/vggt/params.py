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


def side_padding(hn: int, wn: int) -> int:
    """White columns on each side of a portrait `hn x wn` network image.

    VGGT was trained at width 518, so upstream crops a portrait photo to a square or pads it to one (`mode="pad"`).
    """
    return max(0, hn - wn) // 2
