"""OpenCV's `cv2.resize` (`INTER_CUBIC`, `INTER_AREA`) in NumPy: the tap tables of `cv2_resize`, without PyTorch.

`cv2_resize` (the torch version) takes its tables from here; the MLX ports call `resize` on the host array.
Cubic is Keys' kernel (a = -0.75, replicated borders, float64); area is OpenCV's `computeResizeAreaTab` box overlaps
(float32 weights). Horizontal pass first, rounded once at the end when the input holds uint8 levels.
"""

from __future__ import annotations

import functools
import math
from typing import Literal

import numpy as np

_CUBIC_A = -0.75  # fixed: OpenCV's bicubic kernel parameter
_AREA_EPS = 1e-3  # fixed: OpenCV computeResizeAreaTab's threshold for partial source cells

Kind = Literal["cubic", "area"]


@functools.lru_cache(maxsize=64)
def cubic_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices `[n_out, 4]` (int64) and float64 weights of OpenCV's INTER_CUBIC along one axis."""
    scale = n_in / n_out
    a = _CUBIC_A
    idx: list[list[int]] = []
    wts: list[list[float]] = []
    for o in range(n_out):
        f = (o + 0.5) * scale - 0.5
        sx = math.floor(f)
        t = f - sx
        c = [
            ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a,
            ((a + 2) * t - (a + 3)) * t * t + 1,
            ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1,
        ]
        idx.append([min(max(sx - 1 + k, 0), n_in - 1) for k in range(4)])
        wts.append([*c, 1 - sum(c)])
    return np.array(idx, dtype=np.int64), np.array(wts, dtype=np.float64)


@functools.lru_cache(maxsize=64)
def area_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices `[n_out, T]` (int64) and float32 weights of OpenCV's INTER_AREA (shrinking) along one axis."""
    scale = n_in / n_out
    taps: list[list[tuple[int, float]]] = []
    for o in range(n_out):
        f1 = o * scale
        f2 = f1 + scale
        cell = min(scale, n_in - f1)
        s2 = min(math.floor(f2), n_in - 1)
        s1 = min(math.ceil(f1), s2)
        row = []
        if s1 - f1 > _AREA_EPS:
            row.append((s1 - 1, (s1 - f1) / cell))
        row += [(s, 1.0 / cell) for s in range(s1, s2)]
        if f2 - s2 > _AREA_EPS:
            row.append((s2, min(f2 - s2, 1.0, cell) / cell))
        taps.append(row)
    t = max(len(r) for r in taps)
    pad = [row + [(0, 0.0)] * (t - len(row)) for row in taps]
    return (
        np.array([[s for s, _ in row] for row in pad], dtype=np.int64),
        np.array([[w for _, w in row] for row in pad], dtype=np.float32),
    )


def _gather(x: np.ndarray, idx: np.ndarray, wts: np.ndarray) -> np.ndarray:
    """Resample the last axis of `x`: `out[..., o] = sum_k x[..., idx[o, k]] * wts[o, k]`."""
    out = np.zeros((*x.shape[:-1], idx.shape[0]), dtype=x.dtype)
    for k in range(idx.shape[1]):
        out += x[..., idx[:, k]] * wts[:, k].astype(x.dtype)
    return out


def resize(x: np.ndarray, h: int, w: int, kind: Kind, *, levels: bool = True) -> np.ndarray:
    """`cv2.resize` of `[..., H, W]` to `h x w`; float32 (see `cv2_resize.cv2_resize` for `levels`)."""
    dtype = np.float64 if kind == "cubic" else np.float32
    taps = cubic_taps if kind == "cubic" else area_taps
    v = _gather(np.ascontiguousarray(x, dtype=dtype), *taps(x.shape[-1], w))
    v = _gather(np.ascontiguousarray(v.swapaxes(-1, -2)), *taps(x.shape[-2], h)).swapaxes(-1, -2)
    if not levels:
        return v.astype(np.float32)
    if kind == "area" and x.shape[-1] % w == 0 and x.shape[-2] % h == 0:  # OpenCV's integer-factor path: ties round up
        return np.clip(np.floor(v + 0.5), 0, 255).astype(np.float32)
    return np.clip(np.rint(v), 0, 255).astype(np.float32)
