"""S2M2's input padding on NumPy arrays (torch-free): `model.image_pad` with the same pooling and fill."""

from __future__ import annotations

import math

import numpy as np


def _adaptive_mean(x: np.ndarray, size: int, axis: int) -> np.ndarray:
    """`F.adaptive_avg_pool1d` along `axis`: output `i` averages `[floor(i n / size), ceil((i + 1) n / size))`."""
    n = x.shape[axis]
    parts = [
        x.take(range(i * n // size, -((-(i + 1) * n) // size)), axis=axis).mean(axis=axis, keepdims=True)
        for i in range(size)
    ]
    return np.concatenate(parts, axis=axis)


def _bilinear(x: np.ndarray, size: int, axis: int) -> np.ndarray:
    """Half-pixel-centre bilinear resize along `axis` (`F.interpolate(mode="bilinear")`, no antialiasing)."""
    n = x.shape[axis]
    src = np.maximum((np.arange(size, dtype=np.float32) + np.float32(0.5)) * np.float32(n / size) - np.float32(0.5), 0)
    i0 = np.minimum(src.astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    shape = [1] * x.ndim
    shape[axis] = size
    w = (src - i0).astype(np.float32).reshape(shape)
    return x.take(i0, axis=axis) * (1 - w) + x.take(i1, axis=axis) * w


def image_pad(img: np.ndarray, factor: int) -> np.ndarray:
    """Centre-pad `[B, C, H, W]` to multiples of `factor`, filling the border with a blurred image (upstream code)."""
    h, w = img.shape[-2:]
    hn, wn = math.ceil(h / factor) * factor, math.ceil(w / factor) * factor
    top, left = (hn - h) // 2, (wn - w) // 2
    padded = np.pad(img, ((0, 0), (0, 0), (top, hn - h - top), (left, wn - w - left))).astype(np.float32)
    coarse = _adaptive_mean(_adaptive_mean(padded, max(h // factor, 1), 2), max(w // factor, 1), 3)
    fill = _bilinear(_bilinear(coarse, hn, 2), wn, 3)
    fill[:, :, top : top + h, left : left + w] = img
    return fill
