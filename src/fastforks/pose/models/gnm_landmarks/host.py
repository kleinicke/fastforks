"""GNM Prediction's face crop and face finder without torch (the MLX runners'): `crop.py` in NumPy and MLX."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .params import PADDING, PRESCALE

if TYPE_CHECKING:
    from fastforks._core.mlx import mx

    Box = tuple[float, float, float, float]

PASSES, SETTLED = 3, 0.95  # Google's detector: passes at most, box overlap that ends them early


def regions(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres `[P, 2]` and sizes `[P, 2]` (equal sides) of the crops of `boxes` `[P, 4]`."""
    side = (boxes[:, 2:] - boxes[:, :2]).max(1, keepdims=True) * np.float32(PADDING)
    return (boxes[:, :2] + boxes[:, 2:]) * np.float32(0.5), np.repeat(side, 2, 1)


def next_box(points: np.ndarray, height: int, width: int) -> Box | None:
    """The box around face points `[N, 2]`; `None` where they show no face in the image (as Google's detector)."""
    points = points[np.isfinite(points).all(1)]
    if len(points) < 2:  # noqa: PLR2004 - a box takes two points
        return None
    x0, y0, x1, y1 = (*points.min(0).tolist(), *points.max(0).tolist())
    if x1 - x0 < 1 or y1 - y0 < 1 or x0 >= width or y0 >= height or x1 <= 0 or y1 <= 0:
        return None
    return x0, y0, x1, y1


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    shared = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def _axis(start: float, side: float, size: int, length: int, *, replicate: bool) -> tuple[slice, np.ndarray]:
    """The source pixels of one crop axis and their weights `[size, pixels]`: `crop._axes` of one axis, float32."""
    shrink = min(PRESCALE * size / side, 1.0) if side > 0 else 1.0
    count = max(round(length * shrink), 1)  # pixels of the shrunk image
    low = min(max(math.floor(start * shrink) - 1, 0), count - 1)
    high = min(max(math.ceil((start + side) * shrink) + 1, low), count - 1)
    begin = min(math.floor(low / shrink), length - 1)
    end = min(math.ceil((high + 1) / shrink), length)
    f = np.float32
    cell = f(1 / shrink)
    x = np.arange(size, dtype=f)[:, None] * f(side * shrink / size) + f(start * shrink)
    taps = np.arange(math.ceil(1 / shrink) + 1, dtype=f)  # source pixels under one shrunk one
    x0 = np.floor(x)
    out = np.zeros((size, end - begin), f)
    rows = np.arange(size)[:, None]
    for at, weight in ((x0, 1 - (x - x0)), (x0 + 1, x - x0)):
        left = np.clip(at, f(low), f(high)) * cell
        pixels = np.floor(left) + taps
        width = np.maximum(np.minimum(pixels + 1, left + cell) - np.maximum(pixels, left), 0) * (pixels < end)
        width /= width.sum(-1, keepdims=True)
        width *= weight if replicate else weight * ((at >= 0) & (at < count))
        np.add.at(out, (rows, np.clip(pixels.astype(np.int64) - begin, 0, end - begin - 1)), width)
    return slice(begin, end), out


def crop(image: np.ndarray, centre: np.ndarray, side: np.ndarray, size: int, *, replicate: bool) -> mx.array:
    """`crop.crop`: `[P, 3, size, size]` float32 RGB in 0..1, rounded to 8 bits, evaluated on the GPU.

    Args:
        image: `[1, 3, H, W]`, uint8 or float in 0..1.
        centre: `[P, 2]` crop centres in pixels.
        side: `[P, 2]` crop sides in pixels.
        size: Side of the result.
        replicate: Repeat the image's border outside it, else black.
    """
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

    height, width = image.shape[-2:]
    crops = []
    for (cx, cy), s in zip(centre.tolist(), side[:, 0].tolist(), strict=True):
        xs, wx = _axis(cx - s / 2, s, size, width, replicate=replicate)
        ys, wy = _axis(cy - s / 2, s, size, height, replicate=replicate)
        part = mx.array(np.ascontiguousarray(image[0, :, ys, xs])).astype(mx.float32)
        crops.append(mx.array(wy) @ (part @ mx.array(wx.T)))
        mx.eval(crops[-1])
    out = mx.stack(crops)
    return mx.round(out if image.dtype == np.uint8 else out * 255) / 255
