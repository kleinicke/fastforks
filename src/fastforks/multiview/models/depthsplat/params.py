"""DepthSplat's load options, input geometry and fixed config shared by the runners (no PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["C0", "NEIGHBOURS", "RAW_DIM", "SH", "SH_DEGREE", "Params", "network_size"]

SH_DEGREE = 2  # fixed: the released config (gaussian_adapter.sh_degree)
SH = (SH_DEGREE + 1) ** 2  # fixed: SH coefficients per channel
RAW_DIM = 1 + 2 + 3 + 4 + 3 * SH  # fixed: opacity, pixel offset, scales, rotation (x y z w), SH
NEIGHBOURS = 2  # fixed: upstream local_mv_match (cost volume against the nearest cameras when more than 3 views)
C0 = 0.28209479177387814  # fixed: degree-0 SH constant (upstream RGB2SH)


@dataclass(frozen=True)
class Params:
    """Load options and the checkpoint's architecture."""

    long_side: int  # network long side (0: `train_side`)
    cuda_graphs: bool  # kernels: replay the whole forward from a CUDA graph per input shape
    lowest: int  # downsampling of the cost volume, 4 or 8 (upstream `lowest_feature_resolution` = `upsample_factor`)
    scale_max: float  # largest Gaussian scale in the network's scene units (`gaussian_adapter.gaussian_scale_max`)
    near: float  # nearest depth the scene is scaled to: the network is not scale invariant
    train_side: int  # long side of the training images


def network_size(h: int, w: int, p: Params) -> tuple[int, int]:
    """Network input size for an `h x w` image: both sides multiples of 4 cost volume cells (two UNet downsamplings)."""
    s = (p.long_side or p.train_side) / max(h, w)
    m = 4 * p.lowest
    return max(m, round(h * s / m) * m), max(m, round(w * s / m) * m)
