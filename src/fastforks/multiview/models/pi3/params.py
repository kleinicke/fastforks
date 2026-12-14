"""Pi3's load options and network size (read without PyTorch: the MLX runner and the PyTorch ones share them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks.shared.pi3.resize import PATCH, network_size

__all__ = ["PATCH", "Params", "network_size"]


@dataclass(frozen=True)
class Params:
    """Load options."""

    pixel_limit: int  # network pixel budget (upstream PIXEL_LIMIT)
    stream: bool = False  # stage the alternating frame/global decoder blocks from the host
