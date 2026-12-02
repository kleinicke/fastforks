"""Anime line art's card parameters and fixed sizes (no torch: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["PAD", "Params"]

PAD = 256  # fixed: the U-Net's 8 stride-2 levels; upstream resizes the detect image to a multiple of 256


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]`.

    Attributes:
        short_side: The short side of the network input (controlnet_aux detect resolution; rounded to a multiple of 64).
        cuda_graphs: Kernels replays a CUDA graph for small repeated shapes.
    """

    short_side: int
    cuda_graphs: bool = True
