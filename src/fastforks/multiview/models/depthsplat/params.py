"""DepthSplat's load options, input geometry and fixed config shared by the runners (no PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["C0", "MULTIPLE", "NEAR", "NEIGHBOURS", "RAW_DIM", "SH", "SH_DEGREE", "Params", "network_size"]

MULTIPLE = 16  # fixed: 1/4 features, two UNet downsamplings and the 2 x 2 attention splits
SH_DEGREE = 2  # fixed: the released config (gaussian_adapter.sh_degree)
SH = (SH_DEGREE + 1) ** 2  # fixed: SH coefficients per channel
RAW_DIM = 1 + 2 + 3 + 4 + 3 * SH  # fixed: opacity, pixel offset, scales, rotation (x y z w), SH
NEIGHBOURS = 2  # fixed: upstream local_mv_match (cost volume against the nearest cameras when more than 3 views)
C0 = 0.28209479177387814  # fixed: degree-0 SH constant (upstream RGB2SH)
NEAR = 1.0  # fixed: the scene is scaled so that near = 1 (upstream's re10k training bounds: near 1, far 100)


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides rounded to multiples of 16)
    cuda_graphs: bool  # kernels: replay the whole forward from a CUDA graph per input shape


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides multiples of 16."""
    s = long_side / max(h, w)
    return (max(MULTIPLE, round(h * s / MULTIPLE) * MULTIPLE), max(MULTIPLE, round(w * s / MULTIPLE) * MULTIPLE))
