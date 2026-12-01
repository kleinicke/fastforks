"""UniDepth V2 options and the input geometry: torch-free (the MLX runner imports them)."""

from __future__ import annotations

import math
from dataclasses import dataclass

RATIO_BOUNDS = (0.5, 2.5)  # fixed: released config data.augmentations.shape_constraints.ratio_bounds
PIXELS_BOUNDS = (200000, 600000)  # fixed: released config shape_constraints pixels_min / pixels_max
MULTIPLE = 14  # fixed: released config shape_mult


@dataclass(frozen=True)
class Params:
    """Load options."""

    confidence: bool  # compute the confidence map


@dataclass(frozen=True)
class Geometry:
    """Upstream `infer` pre-processing of one input size."""

    paddings: tuple[int, int, int, int]  # left, right, top, bottom
    padded: tuple[int, int]
    net: tuple[int, int]

    @property
    def scales(self) -> tuple[float, float]:
        """Actual resize per axis `(sx, sy)` padded -> network (the sides are rounded up to 14 px)."""
        return self.net[1] / self.padded[1], self.net[0] / self.padded[0]


def geometry(h: int, w: int) -> Geometry:
    """Paddings to the aspect-ratio bounds, then the network size (`get_paddings`, `get_resize_factor`)."""
    ratio = w / h
    target = min(RATIO_BOUNDS[1], max(RATIO_BOUNDS[0], ratio))
    left = right = top = bottom = 0
    ph, pw = h, w
    if ratio > target:  # too wide
        ph = int(w / target)
        top = (ph - h) // 2
        bottom = ph - h - top
    elif ratio < target:  # too tall
        pw = int(h * target)
        left = (pw - w) // 2
        right = pw - w - left
    pixels = min(PIXELS_BOUNDS[1], max(PIXELS_BOUNDS[0], pw * ph))
    f = (pixels / (pw * ph)) ** 0.5
    nh = math.ceil(int(ph * f) / MULTIPLE) * MULTIPLE
    nw = math.ceil(int(pw * f) / MULTIPLE) * MULTIPLE
    return Geometry((left, right, top, bottom), (ph, pw), (nh, nw))
