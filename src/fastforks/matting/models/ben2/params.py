"""BEN2 options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        size: Network input side (square).
        cuda_graphs: Replay the fixed-size network in CUDA kernels mode.
    """

    size: int
    cuda_graphs: bool
