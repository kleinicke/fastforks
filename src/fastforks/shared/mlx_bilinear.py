"""Bilinear resize of NHWC MLX maps as matrix products (torch's `F.interpolate`): no PyTorch."""

from __future__ import annotations

import functools

import numpy as np

from fastforks._core.mlx import mx

__all__ = ["resize"]


@functools.cache
def _taps(n_in: int, n_out: int, *, align_corners: bool) -> np.ndarray:
    """The `[n_out, n_in]` matrix of torch's bilinear resize along one axis."""
    if align_corners:
        src = np.arange(n_out, dtype=np.float64) * ((n_in - 1) / (n_out - 1) if n_out > 1 else 0.0)
    else:
        src = np.maximum((np.arange(n_out, dtype=np.float64) + 0.5) * n_in / n_out - 0.5, 0.0)
    i0 = np.minimum(src.astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w1 = src - i0
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), (1 - w1).astype(np.float32))
    np.add.at(m, (rows, i1), w1.astype(np.float32))
    return m


def resize(x: mx.array, size: tuple[int, int], *, align_corners: bool = False) -> mx.array:
    """`F.interpolate(mode="bilinear")` of the NHWC map `x` to `size`, as one matrix product per axis."""
    n, h, w, c = x.shape
    if w != size[1]:
        m = mx.array(_taps(w, size[1], align_corners=align_corners)).astype(x.dtype)
        x = mx.matmul(m, x.reshape(n * h, w, c)).reshape(n, h, size[1], c)
    if h != size[0]:
        m = mx.array(_taps(h, size[0], align_corners=align_corners)).astype(x.dtype)
        x = mx.matmul(m, x.reshape(n, h, size[1] * c)).reshape(n, size[0], size[1], c)
    return x
