"""Sapiens2 normal network shape, options and input fit: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks.segmentation.models.sapiens2.params import PATCH, Vit

IN_EPS = 1e-5  # fixed: torch InstanceNorm2d default (NormalHead norm)
SHUFFLE = 2  # fixed: NormalHead PixelShuffle factor per upsampling block
LEVELS = 255.0  # fixed: upstream resizes the uint8 image (levels 0..255)
NORM_EPS = 1e-8  # fixed: vis_normal.py clamps the norm before the division
_CAMERA = (1.0, -1.0, -1.0)  # fixed: Sapiens2's (x right, y up, z to the viewer) -> camera (x right, y down, z forward)


@dataclass(frozen=True)
class Arch(Vit):
    """Network shape (card `[params]`)."""

    upsample: tuple[int, ...]  # decode head upsampling-block widths (after the PixelShuffle)
    convs: tuple[int, ...]  # decode head 3 x 3 conv widths


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` (the network shape and its 1024 x 768 input grid)."""


def fit(h: int, w: int, gh: int, gw: int) -> tuple[int, int, int, int]:
    """Upstream `NormalResizePadImage`: resized size and (top, left) padding of an `h` x `w` image in the grid."""
    th, tw = gh * PATCH, gw * PATCH
    s = min(tw / w, th / h)
    nh, nw = int(h * s), int(w * s)
    return nh, nw, (th - nh) // 2, (tw - nw) // 2
