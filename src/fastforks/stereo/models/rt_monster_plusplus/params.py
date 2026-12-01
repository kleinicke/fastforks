"""RT-MonSter++ options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`)."""

    encoder: str  # DINOv2 encoder of the Depth Anything V2 branch
    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
