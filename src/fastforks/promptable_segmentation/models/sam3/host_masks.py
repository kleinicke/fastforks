"""Sparse foreground competition for the portable CPU Object Multiplex output."""

from __future__ import annotations

import numpy as np

from fastforks.shared.torch_cpu_np import fma32, linear_taps

_Box = tuple[int, int, int, int]
_SMALL = 128  # torch's four-corner interpolation kernel uses a different accumulation order


def _bounds(src: np.ndarray, iy: np.ndarray, ix: np.ndarray) -> _Box | None:
    positive = src > 0
    yy, xx = np.flatnonzero(positive.any(axis=1)), np.flatnonzero(positive.any(axis=0))
    if not len(yy):
        return None
    y0, y1 = iy[1].searchsorted(yy[0]), iy[0].searchsorted(yy[-1], side="right")
    x0, x1 = ix[1].searchsorted(xx[0]), ix[0].searchsorted(xx[-1], side="right")
    return int(y0), int(y1), int(x0), int(x1)


def sparse_foreground(low: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Return foreground masks when the support of the interpolated positive logits occupies little of the image."""
    n, ih, iw = low.shape
    h, w = size
    if h + w <= _SMALL or low.dtype != np.float32 or not np.isfinite(low).all():
        return None
    iy, wy = linear_taps(ih, h)
    ix, wx = linear_taps(iw, w)
    boxes = [_bounds(src, iy, ix) for src in low]
    area = sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in (box for box in boxes if box is not None))
    if area > n * h * w // 3:
        return None
    best = np.zeros(size, np.float32)
    owner = np.zeros(size, np.min_scalar_type(n))
    out = np.zeros((n, h, w), np.bool_)
    for i, box in enumerate(boxes):
        if box is None:
            continue
        y0, y1, x0, x1 = box
        if y0 == y1 or x0 == x1:
            continue
        xs = slice(x0, x1)
        first = iy[0, y0]
        src = low[i, first : iy[1, y1 - 1] + 1]
        horizontal = fma32(src[:, ix[0, xs]], wx[0, xs], src[:, ix[1, xs]] * wx[1, xs])
        band = max(1, (1 << 17) // (x1 - x0))
        for start in range(y0, y1, band):
            ys = slice(start, min(y1, start + band))
            values = fma32(
                horizontal[iy[0, ys] - first], wy[0, ys, None], horizontal[iy[1, ys] - first] * wy[1, ys, None]
            )
            take = values > best[ys, xs]
            np.copyto(best[ys, xs], values, where=take)
            np.copyto(owner[ys, xs], i + 1, where=take)
    for i, box in enumerate(boxes):
        if box is not None:
            y0, y1, x0, x1 = box
            out[i, y0:y1, x0:x1] = owner[y0:y1, x0:x1] == i + 1
    return out
