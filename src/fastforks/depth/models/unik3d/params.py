"""UniK3D options, constants and the input geometry: torch-free (the MLX runner imports them)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

HIDDEN = 512  # decoder width
HEADS = 8
EXPANSION = 4
PATCH = 14
LAYERS = (5, 11, 17, 23)  # encoder blocks feeding the decoder ("last" stacking of output_idx 6, 12, 18, 24)
UPS = ((512, 512), (512, 256), (256, 128))  # residual upsampling stages: (channels, output channels)
RATIO_BOUNDS = (0.5, 2.5)  # released config data.shape_constraints
PIXELS_BOUNDS = (200000.0, 600000.0)
SH_PARAMS = (3, 3, 5, 7)  # angular module tokens: pinhole (hfov, cx, cy), SH degree 1, 2, 3
LEVELS = 10  # resolution_level 0-9


@dataclass(frozen=True)
class Params:
    """Load options."""

    resolution_level: int  # 0-9: network input of 200k-240k ... 560k-600k pixels
    confidence: bool  # compute the confidence map


@dataclass(frozen=True)
class Geometry:
    """Upstream `infer` pre-processing of one input size."""

    paddings: tuple[int, int, int, int]  # left, right, top, bottom
    padded: tuple[int, int]
    factor: float
    net: tuple[int, int]


def get_paddings(shape: tuple[int, int]) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Upstream `get_paddings`: zero padding (left, right, top, bottom) to the aspect-ratio bounds, padded size."""
    h, w = shape
    ratio = w / h
    target = min(RATIO_BOUNDS[1], max(RATIO_BOUNDS[0], ratio))
    if ratio > target:
        hn = round(w / target)
        top = (hn - h) // 2
        return (0, 0, top, hn - h - top), (hn, w)
    if ratio < target:
        wn = round(h * target)
        left = (wn - w) // 2
        return (left, wn - w - left, 0, 0), (h, wn)
    return (0, 0, 0, 0), (h, w)


def get_resize_factor(shape: tuple[int, int], level: int) -> tuple[float, tuple[int, int]]:
    """Upstream `get_resize_factor` with `infer`'s `resolution_level` bounds: factor, network size (multiple of 14)."""
    lo, hi = PIXELS_BOUNDS
    step = (hi - lo) / 10
    lo, hi = level * step + lo, (level + 1) * step + lo
    h, w = shape
    n = w * h
    factor = (min(hi, max(lo, n)) / n) ** 0.5
    nh, nw = round(h * factor), round(w * factor)
    return factor, (math.ceil(nh / PATCH) * PATCH, math.ceil(nw / PATCH) * PATCH)


def geometry(h: int, w: int, level: int) -> Geometry:
    """Paddings to the aspect-ratio bounds, then the network size of `level` for an `h x w` input."""
    paddings, padded = get_paddings((h, w))
    factor, net = get_resize_factor(padded, level)
    return Geometry(paddings, padded, factor, net)


def rsh_terms(x: Any, y: Any, z: Any) -> list[Any]:  # noqa: ANN401 - torch tensors or mx arrays (arithmetic only)
    """The 15 terms of upstream's `rsh_cart_3` of the coordinates `x`, `y`, `z` (also the MLX port's)."""
    x2, y2, z2 = x**2, y**2, z**2
    xy, xz, yz = x * y, x * z, y * z
    return [
        -0.48860251190292 * y,
        0.48860251190292 * z,
        -0.48860251190292 * x,
        1.09254843059208 * xy,
        -1.09254843059208 * yz,
        0.94617469575756 * z2 - 0.31539156525252,
        -1.09254843059208 * xz,
        0.54627421529604 * x2 - 0.54627421529604 * y2,
        -0.590043589926644 * y * (3.0 * x2 - y2),
        2.89061144264055 * xy * z,
        0.304697199642977 * y * (1.5 - 7.5 * z2),
        1.24392110863372 * z * (1.5 * z2 - 0.5) - 0.497568443453487 * z,
        0.304697199642977 * x * (1.5 - 7.5 * z2),
        1.44530572132028 * z * (x2 - y2),
        -0.590043589926644 * x * (x2 - 3.0 * y2),
    ]
