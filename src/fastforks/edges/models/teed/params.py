"""TEED's card parameters (no torch: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]`.

    Attributes:
        short_side: The short side of the network input (controlnet_aux detect resolution; rounded to a multiple of 64).
        safe_steps: Quantization steps of the map (controlnet_aux `safe_step`); 0 = the soft map.
        cuda_graphs: Kernels replays a CUDA graph for small repeated shapes.
    """

    short_side: int
    safe_steps: int
    cuda_graphs: bool = True
