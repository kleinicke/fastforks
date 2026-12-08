"""PyTorch's CPU `F.interpolate` bit for bit, without torch: bicubic and bilinear resizes, NCHW float32.

The MLX ports that resized their inputs and outputs with torch on the CPU run these instead, so an MLX call needs no
torch and gives the same numbers. Taps and weights are computed on the host as torch computes them (float32 with
fused multiply-adds: arm64 builds of torch contract `a * b + c`), the sums run in the same order with fused
multiply-adds in Metal kernels. The host's own fused multiply-adds (the bicubic antialias weights) are NumPy's, which
round twice (exact float64 product + sum, then float32): that differs from one rounding only in rare halfway cases
(none in the tests).

- `bicubic`: `F.interpolate(x, size, mode="bicubic", align_corners=False)` (a = -0.75, borders replicated), optionally
  followed by `(x - mean) / std` per channel (`fastforks._core.preprocess.scale`).
- `bilinear_aligned`: `F.interpolate(x, size, mode="bilinear", align_corners=True)` (both of torch's CPU kernels; not
  its single-thread 3-channel case, `torch.get_num_threads() == 1`).
- `bilinear`: `F.interpolate(x, size, mode="bilinear", align_corners=False)`.
- `bilinear_positive` / `matrix_positive`: whether a resized value is positive (mask thresholds), as bools only.
- `antialias_bicubic`: `F.interpolate(x, size, mode="bicubic", align_corners=False, antialias=True)` bit for bit (two
  passes of one Metal kernel, each output summing its taps in torch's order).
- `bicubic_host`: `bicubic` of a NumPy array, by size or by scale factors (`scale_factor=`, as DINOv2's
  `interpolate_pos_encoding`).
- `antialias`: `F.interpolate(x, size, mode="bilinear" | "bicubic", align_corners=False, antialias=True)` (torch's
  PIL-style filter, widened when downscaling) as two matrix products with cached weight matrices. Float32 rounding
  order differs from torch's (max error about 1e-6 on `[0, 1]` images; use `antialias_bicubic` / `antialias_bilinear`
  where exact output matters).
- `antialias_bilinear`: the bilinear twin of `antialias_bicubic`.
- `antialias_host`: the same filter of a NumPy array: bicubic through `antialias_bicubic`'s kernel, bilinear as two
  matrix products in NumPy.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, tuning
from fastforks.shared.torch_cpu_np import linear_taps

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

_A = np.float32(-0.75)  # torch's bicubic coefficient
_F32 = np.float32
_SMALL = 128  # torch's bilinear: outputs with OH + OW <= 128 run its channels-last kernel


def _fma(a: np.ndarray | np.floating, b: np.ndarray | np.floating, c: np.ndarray | np.floating) -> np.ndarray:
    """float32 `a * b + c` (the float64 product of two float32 values is exact)."""
    return np.asarray(np.asarray(a, np.float64) * b + c, np.float32)


def _cc1(x: np.ndarray) -> np.ndarray:
    """Torch's `cubic_convolution1` (`|x| <= 1`)."""
    return _fma(_fma(_F32(_A + 2), x, -_F32(_A + 3)) * x, x, _F32(1))


def _cc2(x: np.ndarray) -> np.ndarray:
    """Torch's `cubic_convolution2` (`1 < |x| < 2`)."""
    return _fma(_fma(_fma(_A, x, -_F32(5) * _A), x, _F32(8) * _A), x, -_F32(4) * _A)


def cubic_taps(n_in: int, n_out: int, scale: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bicubic (`align_corners=False`) taps of one axis: source indices `[4, n_out]` and their float32 weights.

    `scale`: torch's `scale_factor` for this axis (`None`: by size).
    """
    s = _F32(1.0 / scale) if scale else _F32(n_in) / _F32(n_out)
    real = _fma(np.full(n_out, s), np.arange(n_out, dtype=np.float32) + _F32(0.5), _F32(-0.5))
    i = np.floor(real)
    t = (real - i).astype(np.float32)
    i = i.astype(np.int64)
    u = _F32(1) - t  # torch rounds 1 - t, then adds 1 for the last tap (not 2 - t)
    w = np.stack([_cc2(t + _F32(1)), _cc1(t), _cc1(u), _cc2(u + _F32(1))])
    idx = np.stack([np.clip(i + k, 0, n_in - 1) for k in (-1, 0, 1, 2)])
    return idx, w


def linear_taps_aligned(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=True`) taps of one axis: source indices `[2, n_out]` and their float32 weights."""
    s = _F32(n_in - 1) / _F32(n_out - 1) if n_out > 1 else _F32(0)
    real = s * np.arange(n_out, dtype=np.float32)
    i0 = np.minimum(np.floor(real).astype(np.int64), n_in - 1)
    l1 = (real - i0).astype(np.float32)
    return np.stack([i0, np.minimum(i0 + 1, n_in - 1)]), np.stack([_F32(1) - l1, l1])


# one thread per output value of `[N * C, OH, OW]`; rows summed first (x taps), then the rows (y taps), as torch
_BICUBIC = metal_kernel(
    name="torch_bicubic",
    input_names=["x", "iy", "wy", "ix", "wx", "mean", "inv"],
    output_names=["out"],
    source="""
        uint C = x_shape[1], H = x_shape[2], W = x_shape[3], OH = iy_shape[1], OW = ix_shape[1];
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * C * OH * OW) return;
        uint ox = pix % OW, oy = (pix / OW) % OH, nc = pix / (OW * OH);
        // indexed, no `device` pointer: MLX binds an input of a few values (a 1x1 image) as `constant`
        float v = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            size_t row = (size_t(nc) * H + size_t(iy[j * OH + oy])) * W;
            float acc = x[row + ix[ox]] * wx[ox];
            for (uint k = 1; k < 4; ++k) acc = metal::precise::fma(x[row + ix[k * OW + ox]], wx[k * OW + ox], acc);
            float wj = wy[j * OH + oy];
            v = j == 0 ? acc * wj : metal::precise::fma(acc, wj, v);
        }
        if (NORM) v = metal::precise::divide(v - mean[nc % C], inv[nc % C]);
        out[pix] = v;
    """,
)

# one thread per output value. Torch's generic kernel: `w0 * x0 + (w1 * x1)` along x, then the same along y. Outputs
# with OH + OW <= 128 take its channels-last kernel (`_use_vectorized_kernel_cond_2d`): the four corner weights
# `wy * wx`, summed in vector order for the channels of whole 4-lanes, in scalar order (fused) for the rest.
_BILINEAR = metal_kernel(
    name="torch_bilinear_aligned",
    input_names=["x", "iy", "wy", "ix", "wx"],
    output_names=["out"],
    source="""
        uint C = x_shape[1], H = x_shape[2], W = x_shape[3], OH = iy_shape[1], OW = ix_shape[1];
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * C * OH * OW) return;
        uint ox = pix % OW, oy = (pix / OW) % OH, nc = pix / (OW * OH);
        uint x0 = ix[ox], x1 = ix[OW + ox];
        float a0 = wx[ox], a1 = wx[OW + ox], b0 = wy[oy], b1 = wy[OH + oy];
        size_t r0 = (size_t(nc) * H + size_t(iy[oy])) * W, r1 = (size_t(nc) * H + size_t(iy[OH + oy])) * W;
        if (SMALL) {
            float w00 = b0 * a0, w01 = b0 * a1, w10 = b1 * a0, w11 = b1 * a1;
            float p00 = x[r0 + x0] * w00, p01 = x[r0 + x1] * w01, p10 = x[r1 + x0] * w10, p11 = x[r1 + x1] * w11;
            if (nc % C < C - C % 4) {
                out[pix] = p00 + (p01 + (p10 + p11));
            } else {
                float v = metal::precise::fma(x[r0 + x0], w00, p01);
                v = metal::precise::fma(x[r1 + x0], w10, v);
                out[pix] = metal::precise::fma(x[r1 + x1], w11, v);
            }
            return;
        }
        float t0 = metal::precise::fma(x[r0 + x0], a0, x[r0 + x1] * a1);
        float t1 = metal::precise::fma(x[r1 + x0], a0, x[r1 + x1] * a1);
        out[pix] = metal::precise::fma(t0, b0, t1 * b1);
    """,
)


def _run(kernel: object, x: mx.array, size: Sequence[int], taps: tuple, extra: list, template: list) -> mx.array:  # noqa: PLR0913, PLR0917 - the kernel's pieces
    (iy, wy), (ix, wx) = taps
    n, c = x.shape[:2]
    h, w = int(size[0]), int(size[1])
    inputs = [x.astype(mx.float32), mx.array(iy.astype(np.uint32)), mx.array(wy), mx.array(ix.astype(np.uint32))]
    inputs += [mx.array(wx), *extra]
    total = n * c * h * w
    tg = tuning().threadgroup
    return kernel(  # ty: ignore[call-non-callable] - `metal_kernel`'s callable
        inputs=inputs,
        template=template,
        grid=(-(-total // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, c, h, w)],
        output_dtypes=[mx.float32],
    )[0]


def bicubic(
    x: mx.array, size: Sequence[int], mean: Sequence[float] | None = None, std: Sequence[float] | None = None
) -> mx.array:
    """`F.interpolate(x, size, mode="bicubic")` of `[N, C, H, W]` (float32), then `(x - mean) / std` if given."""
    taps = (cubic_taps(x.shape[2], int(size[0])), cubic_taps(x.shape[3], int(size[1])))
    norm = mean is not None and std is not None
    m = mx.array(np.asarray(mean if norm else [0.0], dtype=np.float32))
    s = mx.array(np.asarray(std if norm else [1.0], dtype=np.float32))
    return _run(_BICUBIC, x, size, taps, [m, s], [("NORM", norm)])


def bicubic_host(x: np.ndarray, size: Sequence[int], scale: Sequence[float] | None = None) -> np.ndarray:
    """`F.interpolate(x, size, mode="bicubic")` of a float32 `[..., H, W]` NumPy array (`scale`: the scale factors).

    For the small tables a port builds per input size (position embeddings): the same kernel as `bicubic`, one
    pipeline for every size. In NumPy a ViT-L table cost 20 to 50 ms of every new input size, the kernel 2 to 4 ms.
    """
    sy, sx = scale if scale is not None else (None, None)
    taps = (cubic_taps(x.shape[-2], int(size[0]), sy), cubic_taps(x.shape[-1], int(size[1]), sx))
    maps = mx.array(np.ascontiguousarray(x.reshape(1, -1, *x.shape[-2:]), np.float32))
    plain = [mx.array([0.0]), mx.array([1.0])]  # the unused mean and std
    out = _run(_BICUBIC, maps, size, taps, plain, [("NORM", False)])
    return np.array(out).reshape(*x.shape[:-2], int(size[0]), int(size[1]))


def bilinear(x: mx.array, size: Sequence[int]) -> mx.array:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False)` of `[N, C, H, W]` (float32)."""
    taps = (linear_taps(x.shape[2], int(size[0])), linear_taps(x.shape[3], int(size[1])))
    return _run(_BILINEAR, x, size, taps, [], [("SMALL", int(size[0]) + int(size[1]) <= _SMALL)])


# `_BILINEAR`'s generic arithmetic, but only whether each value is positive is written
_BILINEAR_POSITIVE = metal_kernel(
    name="torch_bilinear_positive",
    input_names=["x", "iy", "wy", "ix", "wx"],
    output_names=["out"],
    source="""
        uint H = x_shape[2], W = x_shape[3], OH = iy_shape[1], OW = ix_shape[1];
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * x_shape[1] * OH * OW) return;
        uint ox = pix % OW, oy = (pix / OW) % OH, nc = pix / (OW * OH);
        uint x0 = ix[ox], x1 = ix[OW + ox];
        float a0 = wx[ox], a1 = wx[OW + ox];
        size_t r0 = (size_t(nc) * H + size_t(iy[oy])) * W, r1 = (size_t(nc) * H + size_t(iy[OH + oy])) * W;
        float t0 = metal::precise::fma(x[r0 + x0], a0, x[r0 + x1] * a1);
        float t1 = metal::precise::fma(x[r1 + x0], a0, x[r1 + x1] * a1);
        out[pix] = metal::precise::fma(t0, wy[oy], t1 * wy[OH + oy]) > 0.0f;
    """,
)

# `wy @ x @ wx.T > 0` for matrices given as their taps `[n_out, taps]`: each column of the window summed along y, then
# the columns along x, both in index order with fused multiply-adds
_MATRIX_POSITIVE = metal_kernel(
    name="sparse_resize_positive",
    input_names=["x", "iy", "wy", "ix", "wx"],
    output_names=["out"],
    source="""
        uint H = x_shape[2], W = x_shape[3], OH = iy_shape[0], TY = iy_shape[1], OW = ix_shape[0], TX = ix_shape[1];
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * x_shape[1] * OH * OW) return;
        uint ox = pix % OW, oy = (pix / OW) % OH, nc = pix / (OW * OH);
        float v = 0.0f;
        for (uint j = 0; j < TX; ++j) {
            size_t col = ix[ox * TX + j];
            float c = 0.0f;
            for (uint i = 0; i < TY; ++i) {
                size_t at = (size_t(nc) * H + size_t(iy[oy * TY + i])) * W + col;
                c = metal::precise::fma(x[at], wy[oy * TY + i], c);
            }
            v = metal::precise::fma(c, wx[ox * TX + j], v);
        }
        out[pix] = v > 0.0f;
    """,
)


def _positive(kernel: object, inputs: list[mx.array], shape: tuple[int, int, int, int]) -> mx.array:
    total = shape[0] * shape[1] * shape[2] * shape[3]
    tg = tuning().threadgroup
    return kernel(  # ty: ignore[call-non-callable] - `metal_kernel`'s callable
        inputs=inputs,
        grid=(-(-total // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.bool_],
    )[0]


def bilinear_positive(x: mx.array, size: Sequence[int]) -> mx.array:
    """`bilinear(x, size) > 0` (bit for bit) without the float32 maps at `size`: a mask's foreground."""
    h, w = int(size[0]), int(size[1])
    if h + w <= _SMALL:  # torch's other summation order
        return bilinear(x, size) > 0
    (iy, wy), (ix, wx) = linear_taps(x.shape[2], h), linear_taps(x.shape[3], w)
    inputs = [x.astype(mx.float32), mx.array(iy.astype(np.uint32)), mx.array(wy)]
    inputs += [mx.array(ix.astype(np.uint32)), mx.array(wx)]
    return _positive(_BILINEAR_POSITIVE, inputs, (*x.shape[:2], h, w))


def matrix_taps(w: np.ndarray) -> tuple[mx.array, mx.array]:
    """The non-zero windows of a resize matrix `[n_out, n_in]`: what `matrix_positive` takes."""
    idx, wt = _taps(w)
    return mx.array(idx.astype(np.uint32)), mx.array(np.ascontiguousarray(wt, np.float32))


def matrix_positive(x: mx.array, taps_y: tuple[mx.array, mx.array], taps_x: tuple[mx.array, mx.array]) -> mx.array:
    """`a @ x @ b.T > 0` of `[N, C, H, W]` float32, `a` and `b` as their `matrix_taps`, no float32 result in memory."""
    shape = (*x.shape[:2], taps_y[0].shape[0], taps_x[0].shape[0])
    return _positive(_MATRIX_POSITIVE, [x.astype(mx.float32), *taps_y, *taps_x], shape)


def bilinear_aligned(x: mx.array, size: Sequence[int]) -> mx.array:
    """`F.interpolate(x, size, mode="bilinear", align_corners=True)` of `[N, C, H, W]` (float32)."""
    taps = (linear_taps_aligned(x.shape[2], int(size[0])), linear_taps_aligned(x.shape[3], int(size[1])))
    return _run(_BILINEAR, x, size, taps, [], [("SMALL", int(size[0]) + int(size[1]) <= _SMALL)])


def _fma(a: np.ndarray | np.float32, b: np.ndarray, c: np.ndarray | np.float32) -> np.ndarray:
    """`a * b + c` rounded once to float32 (the float32 product is exact in float64)."""
    return np.asarray(np.float64(a) * np.float64(b) + np.float64(c), np.float32)


def _sum_in_order(k: np.ndarray) -> np.ndarray:
    """The float32 row sums of `k`, added column by column."""
    total = np.zeros(len(k), np.float32)
    for j in range(k.shape[1]):
        total += k[:, j]
    return total


def _aa_windows(
    n_in: int, n_out: int, mode: Literal["bilinear", "bicubic"], *, in_order: bool
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """`antialias_weights` by window length: (output rows, source columns, weights) of each."""
    f = np.float32  # torch computes the window and the weights in float32
    scale = f(n_in / n_out) if n_in != n_out else f(1)
    half = f(1 if mode == "bilinear" else 2)
    support = half * scale if scale >= 1 else half
    inv = f(1) / scale if scale >= 1 else f(1)
    center = scale * (np.arange(n_out, dtype=f) + f(0.5))
    # torch's `0.5` is a double literal: the window ends and each filter argument are rounded to float32 only once
    lo = np.maximum((np.float64(center - support) + 0.5).astype(np.int64), 0)
    hi = np.minimum((np.float64(center + support) + 0.5).astype(np.int64), n_in)
    # the output pixels of one window length together (a loop over the pixels cost 50 ms at a new RoMa v2 input size)
    for n in sorted(set((hi - lo).tolist())):  # not `np.unique`: it imports `numpy.ma` (6 ms of a first call)
        rows = np.flatnonzero(hi - lo == n)
        cols = lo[rows, None] + np.arange(n)
        near = cols.astype(np.float32) - center[rows, None]
        t = np.abs(((np.asarray(near, np.float64) + 0.5) * float(inv)).astype(np.float32))
        if mode == "bilinear":
            k = np.where(t < f(1), f(1) - t, f(0))
            total = _sum_in_order(k) if in_order else k.sum(axis=1, dtype=np.float32)
        else:  # the polynomials as torch's compiled kernel evaluates them: fused multiply-adds, summed in order
            a = f(-0.5)
            k1 = _fma(_fma(a + f(2), t, -(a + f(3))) * t, t, f(1))
            k2 = _fma(_fma(_fma(a, t, -f(5) * a), t, f(8) * a), t, -f(4) * a)
            k = np.where(t < f(1), k1, np.where(t < f(2), k2, f(0))).astype(np.float32)
            total = _sum_in_order(k)
        yield rows, cols, k / total[:, None]


@lru_cache(maxsize=64)
def antialias_weights(
    n_in: int, n_out: int, mode: Literal["bilinear", "bicubic"], *, in_order: bool = False
) -> np.ndarray:
    """`[n_out, n_in]` float32 matrix of torch's antialiased interpolation (`align_corners=False`) along one axis.

    As `aa_interpolate` of torch's CPU kernels: support 1 (bilinear) or 2 (bicubic, a = -0.5) output pixels scaled by
    `n_in / n_out` when downscaling, window centred on `scale * (i + 0.5)`, weights normalised to sum 1.
    `in_order`: the bilinear weights are summed one by one, as torch (the bicubic ones always are); NumPy's pairwise
    sum differs in the last bit for windows of 8 taps and more.
    """
    w = np.zeros((n_out, n_in), np.float32)
    for rows, cols, values in _aa_windows(n_in, n_out, mode, in_order=in_order):
        w[rows[:, None], cols] = values
    w.flags.writeable = False
    return w


def _window_taps(
    n_in: int, n_out: int, mode: Literal["bilinear", "bicubic"], *, in_order: bool
) -> tuple[np.ndarray, np.ndarray]:
    """`_taps(antialias_weights(...))` without the dense matrix (which cost milliseconds at a large new size)."""
    groups = list(_aa_windows(n_in, n_out, mode, in_order=in_order))
    first = np.zeros(n_out, np.int64)  # the first and one past the last non-zero source column of each output
    last = np.full(n_out, n_in, np.int64)
    for rows, cols, values in groups:
        nz = values != 0
        first[rows] = cols[np.arange(len(rows)), nz.argmax(1)]
        last[rows] = cols[np.arange(len(rows)), values.shape[1] - 1 - nz[:, ::-1].argmax(1)] + 1
    k = int(np.max(last - first))
    steps = first[:, None] + np.arange(k)
    idx = np.minimum(steps, n_in - 1)
    wt = np.zeros((n_out, k), np.float32)
    edge = np.zeros(n_out, np.float32)  # the weight of the last source column: a padded tap past it is `0 * edge`
    for rows, cols, values in groups:
        pos = np.minimum(steps[rows] - cols[:, :1], values.shape[1] - 1)
        wt[rows] = np.take_along_axis(values, pos, 1)
        edge[rows] = np.where(cols[:, -1] == n_in - 1, values[:, -1], np.float32(0))
    pad = np.where(steps >= n_in, edge[:, None] * np.float32(0), np.float32(0))  # the sign of the zero, as `_taps`
    return idx, np.where(steps < last[:, None], wt, pad).astype(np.float32)


def _taps(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(source indices, weights) `[n_out, taps]` of a weight matrix's non-zero window, padded with zero weights."""
    lo = (w != 0).argmax(1)
    hi = w.shape[1] - (w[:, ::-1] != 0).argmax(1)
    k = int((hi - lo).max())
    idx = np.minimum(lo[:, None] + np.arange(k), w.shape[1] - 1)
    return idx, np.take_along_axis(w, idx, 1) * (lo[:, None] + np.arange(k) < hi[:, None])


def antialias_host(x: np.ndarray, size: Sequence[int], mode: Literal["bilinear", "bicubic"]) -> np.ndarray:
    """`F.interpolate(x, size, mode=mode, align_corners=False, antialias=True)` of a `[..., H, W]` float32 array.

    NumPy in, NumPy out. Bicubic runs `antialias_bicubic`'s kernel, bit-identical to torch's CPU kernel (as fused
    multiply-adds in NumPy it cost a position table 10 to 30 ms of every new input size, the kernel 2 to 3 ms);
    bilinear is two matrix products.
    """
    if mode == "bilinear":
        wh = antialias_weights(x.shape[-2], int(size[0]), mode)
        ww = antialias_weights(x.shape[-1], int(size[1]), mode)
        return np.asarray(wh @ (x @ ww.T), np.float32)
    h, w = x.shape[-2:]
    oh, ow = int(size[0]), int(size[1])
    maps = x.reshape(-1, h, w)
    rows = max(1, _AA_BAND // (len(maps) * w))
    parts = []
    for top in range(0, h, rows):  # the columns pass in bands of rows: a large image is never on the GPU as a whole
        band = mx.array(np.ascontiguousarray(maps[:, top : top + rows], np.float32))
        parts.append(_aa_pass(band.reshape(-1, w, 1), ow, "bicubic").reshape(len(maps), -1, ow))
        mx.eval(parts[-1])
    y = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    return np.array(_aa_pass(y, oh, "bicubic")).reshape(*x.shape[:-2], oh, ow)


_AA_BAND = 1 << 22  # fixed: input values per band of `antialias_host`'s columns pass (16 MB)

# one pass of the antialiased filter along the middle axis of `[A, L, B]`: the taps summed in window order with fused
# multiply-adds, as torch's CPU kernel
_AA_PASS = metal_kernel(
    name="torch_antialias_pass",
    input_names=["x", "idx", "wt"],
    output_names=["out"],
    source="""
        uint L = x_shape[1], B = x_shape[2], O = idx_shape[0], T = idx_shape[1];
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * O * B) return;
        uint b = pix % B, o = (pix / B) % O, a = pix / (B * O);
        size_t row = size_t(a) * L;
        float v = x[(row + idx[o * T]) * B + b] * wt[o * T];
        for (uint j = 1; j < T; ++j) v = metal::precise::fma(x[(row + idx[o * T + j]) * B + b], wt[o * T + j], v);
        out[pix] = v;
    """,
)


@lru_cache(maxsize=64)
def _aa_taps(n_in: int, n_out: int, mode: Literal["bilinear", "bicubic"]) -> tuple[np.ndarray, np.ndarray]:
    """The taps of one antialiased axis, kept: finding them in the weight matrix cost milliseconds per call."""
    idx, wt = _window_taps(n_in, n_out, mode, in_order=mode == "bilinear")
    return idx.astype(np.uint32), np.ascontiguousarray(wt, np.float32)


def _aa_pass(x: mx.array, n_out: int, mode: Literal["bilinear", "bicubic"]) -> mx.array:
    """`[A, L, B]` float32 filtered along `L` to `n_out` with torch's antialiased weights, in its summation order."""
    idx, wt = _aa_taps(x.shape[1], n_out, mode)
    a, _, b = x.shape
    tg = tuning().threadgroup
    total = a * len(idx) * b
    return _AA_PASS(
        inputs=[x, mx.array(idx), mx.array(wt)],
        grid=(-(-total // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(a, len(idx), b)],
        output_dtypes=[mx.float32],
    )[0]


def antialias_bicubic(x: mx.array, size: Sequence[int]) -> mx.array:
    """`F.interpolate(x, size, mode="bicubic", align_corners=False, antialias=True)` of `[N, C, H, W]`, bit for bit."""
    n, c, h, w = x.shape
    oh, ow = int(size[0]), int(size[1])
    y = _aa_pass(x.astype(mx.float32).reshape(n * c * h, w, 1), ow, "bicubic")  # columns
    y = _aa_pass(y.reshape(n * c, h, ow), oh, "bicubic")  # then rows
    return y.reshape(n, c, oh, ow)


def antialias_bilinear(x: mx.array, size: Sequence[int]) -> mx.array:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True)` of `[N, C, H, W]`, bit for bit."""
    n, c, h, w = x.shape
    oh, ow = int(size[0]), int(size[1])
    y = _aa_pass(x.astype(mx.float32).reshape(n * c * h, w, 1), ow, "bilinear")  # columns
    y = _aa_pass(y.reshape(n * c, h, ow), oh, "bilinear")  # then rows
    return y.reshape(n, c, oh, ow)


def antialias(
    x: mx.array,
    size: Sequence[int],
    mode: Literal["bilinear", "bicubic"],
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> mx.array:
    """`antialias_host` of `[N, C, H, W]` float32 on the GPU, then `(x - mean) / std` per channel if given."""
    wh = mx.array(antialias_weights(x.shape[-2], int(size[0]), mode))
    ww = mx.array(antialias_weights(x.shape[-1], int(size[1]), mode))
    y = wh @ (x @ ww.T)
    if mean is not None and std is not None:
        y = (y - mx.array(np.asarray(mean, np.float32)).reshape(1, -1, 1, 1)) / mx.array(
            np.asarray(std, np.float32)
        ).reshape(1, -1, 1, 1)
    return y
