"""C-FoundationStereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]` + variant `params`) and load options (card `[options]`)."""

    arch: str  # "fs" (C-FoundationStereo) or "ffs" (C-Fast-FoundationStereo)
    encoder: str  # DINOv2 size ("ffs": only sets the width of the feature slot the ViT filled in FoundationStereo)
    disp_range: int  # the variant's disparity range (TAO `max_disparity`)
    valid_iters: int  # the variant's GRU iterations (TAO `valid_iters`)
    max_disp: int  # option; 0 = `disp_range`
    iters: int  # option; 0 = `valid_iters`


def iters(p: Params) -> int:
    """GRU iterations of this load."""
    return p.iters or p.valid_iters


def max_disp(p: Params) -> int:
    """Disparity range of this load."""
    return p.max_disp or p.disp_range
