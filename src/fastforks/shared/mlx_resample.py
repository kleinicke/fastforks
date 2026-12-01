"""Torch's bilinear resize taps and pinhole rays in MLX (torch-free), shared by the UniDepth V2 and UniK3D ports.

The resize of one axis with a crop and a zero pad folded in is a gather and a lerp; the taps are built on the host as
torch computes them.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np

from fastforks._core.mlx import mx

__all__ = ["Taps", "inverse", "lerp", "line_taps", "net_intrinsics", "rays", "resize_taps"]


def net_intrinsics(k: np.ndarray, paddings: tuple[int, int, int, int], scales: tuple[float, float]) -> np.ndarray:
    """Given intrinsics `[B, 3, 3]` in input pixels -> in network pixels (upstream `PinholeCamera.crop().resize()`)."""
    k = np.array(k, dtype=np.float32)
    k[..., 0, 2] -= np.float32(-paddings[0] - 0.5)
    k[..., 1, 2] -= np.float32(-paddings[2] - 0.5)
    k[..., 0, :] *= np.float32(scales[0])
    k[..., 1, :] *= np.float32(scales[1])
    return k


@functools.lru_cache(maxsize=64)
def line_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=False`) taps of one axis: `(i0, i1, weight of i1)`, as torch computes them (fp32)."""
    scale = np.float32(n_in) / np.float32(n_out)
    pos = np.arange(n_out, dtype=np.float32) + np.float32(0.5)
    src = np.maximum(
        (np.asarray(scale, np.float64) * pos - 0.5).astype(np.float32), np.float32(0)
    )  # torch fuses the multiply-add
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


class Taps(NamedTuple):
    """Two gather indices and their weights along one axis (`lerp`)."""

    i0: mx.array
    i1: mx.array
    w0: mx.array
    w1: mx.array


def _tap_arrays(i0: np.ndarray, i1: np.ndarray, w0: np.ndarray, w1: np.ndarray) -> Taps:
    return Taps(mx.array(i0.astype(np.int32)), mx.array(i1.astype(np.int32)), mx.array(w0), mx.array(w1))


def resize_taps(  # noqa: PLR0913 - the line, the crop and the pad of one axis
    n_in: int, n_out: int, *, lo: int = 0, size: int | None = None, pad: int = 0, outer: int | None = None
) -> Taps:
    """`F.interpolate(mode="bilinear", align_corners=False)` of `n_in` samples to `n_out`, a crop and a pad folded in.

    The padded line has `outer` samples, the source `n_in` of them from `pad` on (zeros elsewhere: a tap there has
    weight 0); the result is cropped to `size` samples from `lo` on.
    """
    outer = n_in if outer is None else outer
    i0, i1, t = line_taps(outer, n_out) if outer != n_in or pad else line_taps(n_in, n_out)
    if size is not None:
        i0, i1, t = i0[lo : lo + size], i1[lo : lo + size], t[lo : lo + size]
    j0, j1 = i0 - pad, i1 - pad
    w0 = np.where((j0 >= 0) & (j0 < n_in), np.float32(1) - t, np.float32(0)).astype(np.float32)
    w1 = np.where((j1 >= 0) & (j1 < n_in), t, np.float32(0)).astype(np.float32)
    return _tap_arrays(np.clip(j0, 0, n_in - 1), np.clip(j1, 0, n_in - 1), w0, w1)


def lerp(x: mx.array, taps: Taps, axis: int) -> mx.array:
    """`x` resampled along `axis` by two taps: `w0 * x[i0] + w1 * x[i1]`."""
    shape = [1] * x.ndim
    shape[axis] = -1
    w0, w1 = taps.w0.reshape(shape).astype(x.dtype), taps.w1.reshape(shape).astype(x.dtype)
    return mx.take(x, taps.i0, axis=axis) * w0 + mx.take(x, taps.i1, axis=axis) * w1


def inverse(fx: mx.array, fy: mx.array, cx: mx.array, cy: mx.array) -> mx.array:
    """`K^-1` `[B, 3, 3]` of `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`."""
    zero, one = mx.zeros_like(fx), mx.ones_like(fx)
    rows = [[1 / fx, zero, -cx / fx], [zero, 1 / fy, -cy / fy], [zero, zero, one]]
    return mx.stack([mx.stack(r, axis=-1) for r in rows], axis=1)


def rays(kinv: mx.array, xs: mx.array, ys: mx.array) -> mx.array:
    """The unit rays `[B, nh, nw, 3]` of the pixel centres `xs` `[nw]`, `ys` `[nh]` (float32)."""

    def row(i: int) -> mx.array:
        k = kinv[:, i]
        return (k[:, 0, None, None] * xs + k[:, 1, None, None] * ys[:, None]) + k[:, 2, None, None]

    r = mx.stack([row(0), row(1), row(2)], axis=-1)
    r = r / mx.maximum(r[..., 2:3], 1e-4)
    return r / mx.maximum(mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True)), 1e-4)
