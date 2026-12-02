"""MegaFlow's load options and architecture (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[options]`."""

    iters: int  # refinement updates (upstream `num_reg_refine`)
