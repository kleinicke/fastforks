"""RoMa v2's load options and fixed sizes (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

MULTIPLE = 16  # fixed: the descriptor's patch size (the coarse size) and the refiners' largest stride times 4
DESCRIPTOR_BLOCKS = 18  # fixed: upstream reads DINOv3 layers 11 and 17; the checkpoint's blocks 18-23 are unused
ANCHOR_WIDTH = 512  # fixed: `RoMaV2.anchor_width`, the denominator of the refiners' displacement scale
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Params:
    """Load options."""

    coarse_size: int  # side of the square the descriptor, matcher and first refinement see (upstream H_lr = W_lr)
    fine_size: int  # side of the square of the second refinement (upstream H_hr = W_hr); 0 = no second refinement
    keep_descriptors: int = 0  # reuse the DINOv3 descriptors of the last N images (sequences, one-to-many); 0 = off


def validate_sizes(ctx: Context) -> None:
    """Raise `ValueError` unless both sizes are multiples of 16."""
    p = ctx.params
    if p.coarse_size % MULTIPLE or p.fine_size % MULTIPLE:
        sizes = f"{p.coarse_size}, {p.fine_size}"
        msg = f"{ctx.variant.ref}: coarse_size and fine_size must be multiples of {MULTIPLE}, not {sizes}"
        raise ValueError(msg)
