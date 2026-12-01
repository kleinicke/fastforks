"""HED's card parameters (no torch: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]`.

    Attributes:
        short_side: The short side of the network input (controlnet_aux detect resolution; rounded to a multiple of 64).
        safe: Quantize the map to 3 levels as controlnet_aux's `safe=True` (`safe_step`).
    """

    short_side: int
    safe: bool
