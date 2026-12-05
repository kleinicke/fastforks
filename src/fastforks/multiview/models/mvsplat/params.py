"""MVSplat's fixed sizes, load options and network size (no PyTorch: shared with the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CANDIDATES",
    "FEATURES",
    "MEAN",
    "MULTIPLE",
    "NEAR",
    "RAW_DIM",
    "SCALE_MAX",
    "SCALE_MIN",
    "SH",
    "SH_DEGREE",
    "SPLITS",
    "STD",
    "Params",
    "network_size",
]

MULTIPLE = 16  # fixed: 1/4 features, 2 x 2 attention splits, the U-Nets' downsamplings
FEATURES = 128  # fixed: the released config (d_feature)
CANDIDATES = 128  # fixed: inverse-depth candidates (num_depth_candidates)
SPLITS = 2  # fixed: multiview_trans_attn_split
SH_DEGREE = 4  # fixed: the released config (gaussian_adapter.sh_degree)
SH = (SH_DEGREE + 1) ** 2  # fixed: SH coefficients per channel
RAW_DIM = 2 + 3 + 4 + 3 * SH  # fixed: pixel offset, scales, rotation (x y z w), SH
SCALE_MIN, SCALE_MAX = 0.5, 15.0  # fixed: gaussian_scale_min / max
NEAR = 1.0  # fixed: the scene is scaled so that near = 1 (upstream's re10k training bounds: near 1, far 100)
MEAN = (0.485, 0.456, 0.406)  # fixed: ImageNet normalisation of the UniMatch backbone
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides rounded to multiples of 16)


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides multiples of 16."""
    s = long_side / max(h, w)
    return (max(MULTIPLE, round(h * s / MULTIPLE) * MULTIPLE), max(MULTIPLE, round(w * s / MULTIPLE) * MULTIPLE))
