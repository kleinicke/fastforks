"""Bilinear resizes of an 8-bit-valued image on the MLX GPU, bit-exact: Pillow's and torch's uint8 antialiased one.

Fixed-point weights from the host, each of the two passes rounded and clipped to uint8, one Metal kernel for both
(nothing compiled per size). The arithmetic is integer, so the results equal the CPU's bit for bit.
"""

from __future__ import annotations

import math

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, runtime_sizes, tuning
from fastforks.shared.pil_resize_host import PIL_BITS, pil_taps, torch_u8_taps

__all__ = ["padded_lookup", "pil_bilinear", "pil_bilinear_planes", "torch_u8_bilinear"]


def pil_bilinear(x: mx.array, size: tuple[int, int]) -> mx.array:
    """Pillow `Image.resize(BILINEAR)` of a uint8 `[B, C, H, W]` array to `size` (H, W), uint8.

    Vertical pass first only when the height shrinks by more than twice the width's reduction (as `pil_resize_host`).
    """
    b, c = x.shape[:2]
    y = x.reshape(b * c, *x.shape[2:])
    (h, w), (nh, nw) = y.shape[1:], size
    passes = [(2, w, nw), (1, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    for axis, n_in, n_out in passes:
        if n_in != n_out:
            y = _u8_pass(y, axis, *pil_taps(n_in, n_out), PIL_BITS)
    return y.reshape(b, c, *y.shape[1:])


def pil_bilinear_planes(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`pil_resize_host.pil_bilinear_host` on the GPU: a `[B, C, H, W]` NumPy array of integers 0..255 -> float32."""
    y = pil_bilinear(mx.array(np.ascontiguousarray(x, dtype=np.uint8)), size)
    return np.array(y.astype(mx.float32))


# one thread per output value of one pass over a uint8 `[N, H, W]` array (AXIS 1: rows, 2: columns); a kernel, not
# gathers: those held one int32 copy of the intermediate per tap (over 100 MiB for a 1080p frame)
_U8_PASS = metal_kernel(
    name="u8_antialias_pass",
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
    """One axis of a uint8 `[N, H, W]` array with fixed-point taps of `bits` fraction bits (`_U8_PASS`)."""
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


# one thread per output value: the level looked up in its channel's column of the table, 0 outside the image
_PADDED_LOOKUP = metal_kernel(
    name="u8_padded_lookup",
    input_names=["x", "table", "side"],
    output_names=["out"],
    source="""
        uint H = x_shape[1], W = x_shape[2], S = side[0];
        uint i = thread_position_in_grid.x;
        if (i >= S * S * 3) return;
        uint c = i % 3, col = (i / 3) % S, row = i / (3 * S);
        out[i] = row < H && col < W ? table[uint(x[(size_t(c) * H + row) * W + col]) * 3 + c] : 0.0f;
    """,
)


def padded_lookup(x: mx.array, table: mx.array, side: int) -> mx.array:
    """uint8 `[3, H, W]` through a float32 `[256, 3]` table -> `[1, side, side, 3]`, zero below and right of the image.

    A table the host computed gives its normalisation bit for bit (Metal's fast-math division would not).
    """
    tg = tuning().threadgroup
    return _PADDED_LOOKUP(
        inputs=[x, table, runtime_sizes(side, 0)],
        grid=(-(-side * side * 3 // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, side, side, 3)],
        output_dtypes=[mx.float32],
    )[0]
