"""track_on `Params`, importable without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    arch: str  # DINOv3 backbone of the ViT-Adapter ("vits16plus")
    vit_scale: float  # upstream vit_upsample_factor: the ViT input is this much larger than the network frame
    height: int  # the network's frame size (upstream input_size)
    width: int
    memory: int  # inference memory in frames (upstream M_i)
    support_grid: int  # support points per side on frame 0 (upstream support_grid_size; 0 = none)
