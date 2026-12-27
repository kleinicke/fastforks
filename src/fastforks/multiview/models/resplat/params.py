"""ReSplat's load options, input geometry and the constants the runners share (no PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["SH", "SPREAD", "Params", "network_size"]

SH = 16  # fixed: SH degree 3 (gaussian_adapter.sh_degree)
SPREAD = 1.6  # fixed: the scene is scaled so that the farthest camera is this far from the middle one (own sweep)


@dataclass(frozen=True)
class Params:
    """Architecture (variant params) and load options."""

    vit: str  # monodepth_vit_type
    channels: int  # gaussian_regressor_channels
    latent: int  # latent_downsample
    fixed_latent: bool  # fixed_latent_size
    gaussians_per_point: int  # init_gaussian_multiple
    same_points: bool  # refine_same_num_points
    lowest: int  # lowest_feature_resolution = upsample_factor
    size_multiple: int  # network sides are multiples of this
    train_size: tuple[int, int]  # training resolution (h, w)
    near: float  # training depth bounds, in the scaled scene (used without depth_range)
    far: float
    long_side: int  # network long side (0: the training size's)
    iters: int  # recurrent refinement steps (upstream num_refine; the option was `refine` until 0.2.0)


def network_size(h: int, w: int, p: Params) -> tuple[int, int]:
    """Network input size of an `h x w` image."""
    m = p.size_multiple
    s = (p.long_side or max(p.train_size)) / max(h, w)
    return (max(m, round(h * s / m) * m), max(m, round(w * s / m) * m))
