"""MEMFOF's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    iters: int  # flow updates after the initial regression (upstream `iters`)
    scale: Literal[0, 1]  # upstream `get_val_scale`: 1 = the frames are upsampled 2x (its KITTI / Sintel evaluation)
