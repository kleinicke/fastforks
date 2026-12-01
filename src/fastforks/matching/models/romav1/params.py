"""RoMa v1's load options and fixed sizes (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

PATCH = 14  # fixed: DINOv2's patch size (the coarse size)
FINE_MULTIPLE = 8  # fixed: the refiners' largest stride in the upsampling pass


@dataclass(frozen=True)
class Params:
    """Load options."""

    coarse_size: int  # side of the square of the coarse pass (upstream coarse_res); a multiple of 14
    fine_size: int  # side of the square of the upsampling pass (upstream upsample_res); 0 = none; a multiple of 8


def check_sizes(ctx: Context) -> None:
    """Raise `ValueError` unless the coarse size is a multiple of 14 and the fine size of 8."""
    p = ctx.params
    if p.coarse_size % PATCH or p.fine_size % FINE_MULTIPLE:
        msg = (
            f"{ctx.variant.ref}: coarse_size must be a multiple of {PATCH} and fine_size of {FINE_MULTIPLE}, "
            f"not {p.coarse_size}, {p.fine_size}"
        )
        raise ValueError(msg)
