"""Bilinear resizes of an 8-bit-valued image on the MLX GPU, bit-exact: Pillow's and torch's uint8 antialiased one.

Fixed-point weights from the host, each of the two passes rounded and clipped to uint8, nothing compiled per size.
Pillow's are plain array operations (one gather and multiply-add per filter tap), torch's one Metal kernel.
"""

from __future__ import annotations

import math

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, runtime_sizes, tuning
from fastforks.shared.pil_resize_host import PIL_BITS, pil_taps, torch_u8_taps

__all__ = ["pil_bilinear", "torch_u8_bilinear"]


def pil_bilinear(x: mx.array, size: tuple[int, int]) -> mx.array:
    """Pillow `Image.resize(BILINEAR)` of an int32 `[B, H, W, C]` array of values 0..255 to `size` (H, W), int32.

    Vertical pass first only when the height shrinks by more than twice the width's reduction (as `pil_resize_host`).
    """
    (h, w), (nh, nw) = x.shape[1:3], size
    passes = [(2, w, nw), (1, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    for axis, n_in, n_out in passes:
        if n_in != n_out:
            x = _pass(x, axis, *pil_taps(n_in, n_out), PIL_BITS)
    return x


# one thread per output value of one pass over a uint8 `[N, H, W]` array (AXIS 1: rows, 2: columns); a kernel, not
# gathers: those held one int32 copy of the intermediate per tap (over 100 MiB for a 1080p frame)
_U8_PASS = metal_kernel(
    name="torch_u8_antialias_pass",
    input_names=["x", "idx", "k", "bits"],
    output_names=["out"],
    source="""
        uint H = x_shape[1], W = x_shape[2], O = idx_shape[0], T = idx_shape[1];
        uint OH = AXIS == 1 ? O : H, OW = AXIS == 2 ? O : W;
        uint pix = thread_position_in_grid.x;
        if (pix >= x_shape[0] * OH * OW) return;
        uint col = pix % OW, row = (pix / OW) % OH, n = pix / (OW * OH);
        uint o = AXIS == 1 ? row : col;
        int acc = 1 << (bits[0] - 1);
        for (uint j = 0; j < T; ++j) {
            uint s = idx[o * T + j];
            uint r = AXIS == 1 ? s : row, c = AXIS == 2 ? s : col;
            acc += int(x[(size_t(n) * H + r) * W + c]) * k[o * T + j];
        }
        out[pix] = uchar(clamp(acc >> bits[0], 0, 255));
    """,
)


def torch_u8_bilinear(x: mx.array, size: tuple[int, int]) -> mx.array:
    """As torch's CPU `interpolate(mode="bilinear", antialias=True)` of a uint8 `[B, C, H, W]` array, bit-exact.

    Pillow's filter in torch's fixed point (`pil_resize_host.torch_u8_taps`), the columns pass always first.
    """
    b, c = x.shape[:2]
    y = x.reshape(b * c, *x.shape[2:])
    for axis, n_out in ((2, int(size[1])), (1, int(size[0]))):
        if y.shape[axis] != n_out:
            y = _u8_pass(y, axis, *torch_u8_taps(y.shape[axis], n_out))
    return y.reshape(b, c, *y.shape[1:])


def _u8_pass(x: mx.array, axis: int, idx: np.ndarray, k: np.ndarray, bits: int) -> mx.array:
    """One axis of a uint8 `[N, H, W]` array with torch's fixed-point taps (`_U8_PASS`)."""
    shape = list(x.shape)
    shape[axis] = len(idx)
    total, tg = math.prod(shape), tuning().threadgroup
    return _U8_PASS(
        inputs=[x, mx.array(idx.astype(np.uint32)), mx.array(np.ascontiguousarray(k)), runtime_sizes(bits, 0)],
        template=[("AXIS", axis)],
        grid=(-(-total // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[tuple(shape)],
        output_dtypes=[mx.uint8],
    )[0]


def _pass(x: mx.array, axis: int, idx: np.ndarray, k: np.ndarray, bits: int) -> mx.array:
    """One axis (1: rows, 2: columns) of an int32 `[B, H, W, C]` array with fixed-point taps, rounded to uint8."""
    n_out = len(idx)
    shape = (1, 1, n_out, 1) if axis == 2 else (1, n_out, 1, 1)  # noqa: PLR2004 - the columns pass
    acc = mx.array(1 << (bits - 1), dtype=mx.int32)
    for j in range(idx.shape[1]):
        weight = mx.array(np.ascontiguousarray(k[:, j])).reshape(shape)
        acc = acc + mx.take(x, mx.array(idx[:, j].astype(np.int32)), axis=axis) * weight
    return mx.clip(acc >> bits, 0, 255)
