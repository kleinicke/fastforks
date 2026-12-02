"""U²-Net options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`.

    Attributes:
        size: Network input side (square).
        arch: `"u2net"` (full, 44 M parameters) or `"u2netp"` (small, 1.1 M).
    """

    size: int
    arch: str
    cuda_graphs: bool = True
