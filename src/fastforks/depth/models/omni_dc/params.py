"""Omni-DC options: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Options for the depth completion runner."""

    cuda_graphs: bool
