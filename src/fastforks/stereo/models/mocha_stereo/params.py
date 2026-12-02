"""MoCha-Stereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`) and load options (card `[options]`)."""

    max_disp: int
    mccv: bool  # motif channel correlation volume (V1); V2 feeds the plain left features to the hourglass
    iters: int
    cuda_graphs: bool  # kernels replays CUDA graphs for small repeated shapes
