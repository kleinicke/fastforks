"""RIFE's load options and architecture (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    scales: tuple[int, ...]  # the five IFBlocks' downscale factors (upstream `scale_list` at `scale` 1)
    c4: int  # width of the last IFBlock
    cuda_graphs: bool
    flow_scale: float  # size of the flow estimation, relative to the frames
