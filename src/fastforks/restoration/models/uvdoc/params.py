"""UVDoc's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]`."""

    scale: int  # 1
    num_filter: int  # 32
    kernel_size: int  # 5
    size: tuple[int, int]  # network input (height, width)
    key: str  # checkpoint key ("model_state")
