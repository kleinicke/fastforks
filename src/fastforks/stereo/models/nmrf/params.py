"""NMRF-Stereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`)."""

    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
