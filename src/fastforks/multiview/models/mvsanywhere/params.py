"""MVSAnywhere's load options (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # network long side (both sides rounded to multiples of 16)
    refinement_steps: int  # depth-range refinement passes (upstream num_refinement_steps)
    cuda_graphs: bool  # kernels: replay a CUDA graph of the forward per input shapes (option)
