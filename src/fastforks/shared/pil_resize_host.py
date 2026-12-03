"""Pillow's bilinear resize of an 8-bit-valued array in NumPy, bit-exact (`shared.pil_resize` without torch)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

__all__ = ["PIL_BITS", "pil_bilinear_host", "pil_taps"]

PIL_BITS = 22  # fixed: Pillow `PRECISION_BITS` of the 8-bit resampling (`shared.pil_resize.PIL_BITS`)


@lru_cache(maxsize=16)
def pil_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Pillow's bilinear `precompute_coeffs` + `normalize_coeffs_8bpc` in NumPy: indices, int weights `[n_out, K]`."""
    scale = n_in / n_out
    fs = max(scale, 1.0)  # the filter widens when downscaling (antialiasing)
    center = (np.arange(n_out, dtype=np.float64) + 0.5) * scale
    lo = np.maximum(np.trunc(center - fs + 0.5), 0)
    n = np.minimum(np.trunc(center + fs + 0.5), n_in) - lo
    t = np.arange(math.ceil(fs) * 2 + 1, dtype=np.float64)[: int(n.max())]  # trailing taps are zero for every output
    w = np.maximum(1 - np.abs((t + lo[:, None] - center[:, None] + 0.5) * (1 / fs)), 0)
    w = np.where(t < n[:, None], w, 0.0)
    w = w / w.sum(1, keepdims=True) * (1 << PIL_BITS)
    k = np.trunc(w + np.where(w < 0, -0.5, 0.5)).astype(np.int32)  # (int)(k * 2^22 +- 0.5)
    return np.minimum(lo[:, None] + t, n_in - 1).astype(np.int64), k


def pil_bilinear_host(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Pillow `Image.resize(BILINEAR)` of a uint8-valued `[B, C, H, W]` array, bit-exact (`shared.pil_resize` in NumPy).

    Two passes in Pillow's fixed-point arithmetic, each rounded to uint8; vertical first only when the height shrinks
    by more than twice the width's reduction.
    """
    (h, w), (nh, nw) = x.shape[-2:], size
    passes = [(-1, w, nw), (-2, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    x = x.astype(np.int32)
    for axis, n_in, n_out in passes:
        if n_in == n_out:
            continue
        idx, k = pil_taps(n_in, n_out)
        k = k.reshape(*k.shape, *[1] * (-1 - axis)) if axis == -2 else k  # noqa: PLR2004 - the rows pass's width
        acc = np.take(x, idx[:, 0], axis=axis) * k[:, 0] + (1 << (PIL_BITS - 1))
        for j in range(1, idx.shape[1]):
            acc += np.take(x, idx[:, j], axis=axis) * k[:, j]
        x = np.clip(acc >> PIL_BITS, 0, 255)
    return x.astype(np.float32)
