"""Local operations (convolutions, row-wise attention) in strips of rows: less memory, the same result."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def row_strips(
    fn: Callable[..., torch.Tensor], xs: Sequence[torch.Tensor], rows: int, halo: int, stride: int = 1
) -> torch.Tensor:
    """`fn(*xs)` (`[N, C, H, ...]`, channels-last out) in strips of `rows` rows: one strip of its intermediates alive.

    `halo`: the rows `fn` reads on each side of a strip; what the zero padding at a strip's edge reaches is dropped.
    `stride`: input rows per output row, a divisor of `rows` and `halo`. One call for a map of about one strip.
    """
    height = xs[0].shape[2]
    if rows + 2 * halo >= height:
        return fn(*xs)
    out = xs[0]  # replaced at the first strip, which knows the output's shape and dtype
    for r0 in range(0, height, rows):
        a, r1 = max(0, r0 - halo), min(height, r0 + rows)
        y = fn(*[x[:, :, a : r1 + halo] for x in xs])
        if r0 == 0:
            shape = (*y.shape[:2], -(-height // stride), *y.shape[3:])
            mf = torch.channels_last if y.dim() == 4 else torch.channels_last_3d  # noqa: PLR2004 - 4-D: NCHW
            out = torch.empty(shape, device=y.device, dtype=y.dtype, memory_format=mf)
        o0, o1 = r0 // stride, -(-r1 // stride)
        out[:, :, o0:o1] = y[:, :, o0 - a // stride : o1 - a // stride]
        del y
    return out
