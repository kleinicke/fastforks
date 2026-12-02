"""Fast-ACVNet options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture of a variant (card `[params]` + variant `params`)."""

    plus: bool
    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
