"""NeuFlow v2's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[options]`."""

    iters: int  # refinements at 1/8 resolution (upstream `iters_s8`)
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
