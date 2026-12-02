"""LiteAnyStereo v2 options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture of a variant (card `[params]` + variant `params`)."""

    size: str  # "s", "m", "l" (feed-forward) or "h" (iterative)
    max_disp: int
    iters: int  # LAS2-H update iterations
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
