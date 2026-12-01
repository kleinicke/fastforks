"""MemFlow's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    iters: int  # flow updates (upstream `val_decoder_depth`)
    train_avg_length: float  # upstream config value of the attention scale (tokens of its training crop at 1/8, x1.5)
    cuda_graphs: bool
