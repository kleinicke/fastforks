"""AnySplat's fixed sizes, load options and network size (read without PyTorch: the MLX runner and the others)."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = 14  # fixed: the ViT patch size
SH_DEGREE = 4  # fixed: the released config (gaussian_adapter.sh_degree)
SH = (SH_DEGREE + 1) ** 2  # fixed: SH coefficients per channel
GS_DIM = 1 + 3 + 4 + 3 * SH  # fixed: per pixel: opacity, scales, rotation (x y z w), SH; the head adds 1 confidence


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides rounded to multiples of 14)
    voxel_size: float  # Gaussian fusion voxel edge in scene units (0: one Gaussian per pixel)


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides multiples of 14."""
    s = long_side / max(h, w)
    return (max(PATCH, round(h * s / PATCH) * PATCH), max(PATCH, round(w * s / PATCH) * PATCH))
