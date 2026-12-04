"""Pi3's load options and network size (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

import math
from dataclasses import dataclass

PATCH = 14  # fixed: the ViT patch size


@dataclass(frozen=True)
class Params:
    """Load options."""

    pixel_limit: int  # network pixel budget (upstream PIXEL_LIMIT)
    stream: bool = False  # stage the alternating frame/global decoder blocks from the host


def network_size(h: int, w: int, pixel_limit: int) -> tuple[int, int]:
    """Upstream `load_images_as_tensor`: the largest multiple-of-14 size of about `pixel_limit` pixels."""
    s = math.sqrt(pixel_limit / (w * h))
    wt, ht = w * s, h * s
    k, m = round(wt / PATCH), round(ht / PATCH)
    while (k * PATCH) * (m * PATCH) > pixel_limit:
        if k / m > wt / ht:
            k -= 1
        else:
            m -= 1
    return max(1, m) * PATCH, max(1, k) * PATCH
