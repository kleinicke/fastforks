"""WAFT's load options and architecture (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[options]`."""

    iters: int  # warping iterations (upstream config/eval: 5)
    cuda_graphs: bool


PAD_MULTIPLE = 112  # fixed: the combined patch-size constraint of the two ViTs
