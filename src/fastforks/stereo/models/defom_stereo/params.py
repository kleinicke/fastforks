"""DEFOM-Stereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`) and load options (card `[options]`)."""

    encoder: str  # DINOv2 encoder of the Depth Anything V2 branch
    iters: int
    scale_iters: int
