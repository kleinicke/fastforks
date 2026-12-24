"""What the trackers that see the whole clip share: reading its frames and splitting its queries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable


def read_frames(
    frames: Callable[[int], torch.Tensor],
    steps: range,
    size: tuple[int, int],
    *,
    align_corners: bool = False,
    antialias: bool = False,
) -> torch.Tensor:
    """The frames `steps` as `[len(steps), 3, *size]` (bilinear).

    Frames larger than `size` are resized one by one: only one of them is in memory at its full size.
    """

    def resized(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size, mode="bilinear", align_corners=align_corners, antialias=antialias)

    first = frames(steps[0])
    rest = (frames(t) for t in steps[1:])
    if torch.compiler.is_exporting() or first.shape[-2] * first.shape[-1] <= size[0] * size[1]:
        return resized(torch.cat([first, *rest]))  # exported: one resize in the graph
    first = resized(first)
    return torch.cat([first, *map(resized, rest)])


def queries_per_pass(n: int) -> int:
    """How many tracks of `n` frames the kernels refine together: about 6144 rows of the mixer, at most 256 tracks."""
    return max(16, min(256, 6144 // n))
