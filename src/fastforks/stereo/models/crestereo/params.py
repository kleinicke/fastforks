"""CREStereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Load options (card `[options]`)."""

    iters: int
    cuda_graphs: bool  # kernels replays CUDA graphs for small repeated shapes
