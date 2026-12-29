"""MVSAnywhere's load options (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides are rounded up to multiples of 32)
    refinement_steps: int  # depth-range refinement passes (upstream num_refinement_steps)
    cuda_graphs: bool  # kernels: replay a CUDA graph of the forward per input shapes (option)


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Network input size for an `h x w` image: long side `long_side`, both sides rounded up to multiples of 32.

    The network also runs at odd multiples of 16, but its depth is much worse there, the authors' code included
    (ETH3D, within 3 % of the true depth: 97 % at 448 x 640, 67 % at 432 x 640).
    """
    unit = 32 * max(h, w)
    return -(-h * long_side // unit) * 32, -(-w * long_side // unit) * 32
