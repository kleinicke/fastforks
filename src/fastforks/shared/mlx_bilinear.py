"""Bilinear resize of NHWC MLX maps (torch's `F.interpolate`), as matrix products or per output pixel: no PyTorch."""

from __future__ import annotations

import functools

import numpy as np

from fastforks._core.mlx import metal_kernel, mx

__all__ = ["resize", "resize_pixels"]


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


# one thread per output pixel: columns first, then rows, each `fma(w1, p1, w0 * p0)` as the matrix products round it
_PIXELS = metal_kernel(
    name="bilinear_pixels",
    input_names=["x", "iy", "wy", "ix", "wx"],
    output_names=["out"],
    source="""
        uint ox = thread_position_in_grid.x, oy = thread_position_in_grid.y, n = thread_position_in_grid.z;
        uint H = x_shape[1], W = x_shape[2], OH = iy_shape[1], OW = ix_shape[1];
        size_t r0 = (size_t(n) * H + iy[oy]) * W, r1 = (size_t(n) * H + iy[OH + oy]) * W;
        uint x0 = ix[ox], x1 = ix[OW + ox];
        float a0 = wx[ox], a1 = wx[OW + ox], b0 = wy[oy], b1 = wy[OH + oy];
        size_t o = ((size_t(n) * OH + oy) * OW + ox) * C;
        // indexed, no `device` pointer: MLX binds an input of a few values as `constant`
        for (uint c = 0; c < uint(C); ++c) {
            float top = metal::precise::fma(a1, x[(r0 + x1) * C + c], a0 * x[(r0 + x0) * C + c]);
            float bottom = metal::precise::fma(a1, x[(r1 + x1) * C + c], a0 * x[(r1 + x0) * C + c]);
            out[o + c] = metal::precise::fma(b1, bottom, b0 * top);
        }
    """,
)


def _two_taps(n_in: int, n_out: int) -> tuple[mx.array, mx.array]:
    """The non-zeros of `_taps` (`align_corners=False`): source indices `[2, n_out]` and their float32 weights."""
    src = np.maximum((np.arange(n_out, dtype=np.float64) + 0.5) * n_in / n_out - 0.5, 0.0)
    i0 = np.minimum(src.astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w0, w1 = (1 - (src - i0)).astype(np.float32), (src - i0).astype(np.float32)
    edge = i0 == i1  # past the last sample: both weights on it, as `_taps` adds them
    w0, w1 = np.where(edge, w0 + w1, w0), np.where(edge, np.float32(0), w1)
    return mx.array(np.stack([i0, i1]).astype(np.uint32)), mx.array(np.stack([w0, w1]))


def resize_pixels(x: mx.array, size: tuple[int, int]) -> mx.array:
    """`resize(x, size)` of a float32 map in one kernel over the output pixels: no dense matrix, no in-between map.

    For large outputs of several channels. On the M1 Pro the values are `resize`'s bit for bit at 2 or more channels
    on the sizes tested; the matrix-vector product of one channel rounds differently (up to a few ulp).
    """
    n, h, w, c = x.shape
    oh, ow = int(size[0]), int(size[1])
    if (h, w) == (oh, ow):
        return x
    (out,) = _PIXELS(
        inputs=[x, *_two_taps(h, oh), *_two_taps(w, ow)],
        template=[("C", c)],
        grid=(ow, oh, n),
        threadgroup=(32, 8, 1),
        output_shapes=[(n, oh, ow, c)],
        output_dtypes=[mx.float32],
    )
    return out
