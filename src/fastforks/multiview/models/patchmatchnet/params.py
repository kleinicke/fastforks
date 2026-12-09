"""PatchmatchNet's load options (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Load options."""

    cuda_graphs: bool  # kernels: replay the features and PatchMatch stages from a CUDA graph per input shape
