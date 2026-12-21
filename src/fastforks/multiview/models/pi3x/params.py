"""Pi3X's load options (read without PyTorch: the MLX runner and the PyTorch one share them)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Network pixel budget and dense head batch size."""

    pixel_limit: int
    head_chunk_size: int
