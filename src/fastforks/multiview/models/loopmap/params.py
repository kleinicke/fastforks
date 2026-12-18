"""LoopMap's load options (read without PyTorch: the MLX runner and the PyTorch one share them)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["PATIENCE", "Params"]

PATIENCE = 1  # upstream's default stopping rule: one transition below the cutoff


@dataclass(frozen=True)
class Params:
    """Inference resolution, refinement budget and memory schedule."""

    long_side: int
    max_steps: int
    cutoff: float
    offload: bool
    chunk_tokens: int
