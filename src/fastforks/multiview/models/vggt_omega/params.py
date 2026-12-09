"""VGGT-Omega's load options and network size (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

import math
from dataclasses import dataclass

PATCH = 16  # fixed: the ViT patch size


@dataclass(frozen=True)
class Params:
    """Load options."""

    area_side: int  # upstream "balanced" resolution: about (area_side / 16)^2 patches per view
    stream: bool = False


def network_size(h: int, w: int, area_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: upstream `_balanced_target_shape` (multiples of 16)."""
    tokens = (area_side // PATCH) ** 2
    wp = math.sqrt(tokens / (h / max(w, 1)))
    hp = tokens / wp
    return max(1, round(hp)) * PATCH, max(1, round(wp)) * PATCH
