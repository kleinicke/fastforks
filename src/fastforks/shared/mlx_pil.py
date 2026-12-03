"""Pillow's bilinear resize of an 8-bit-valued image on the MLX GPU, bit-exact (`shared.pil_resize_host` in MLX).

Plain integer array operations (no kernel of its own, nothing compiled per size): Pillow's fixed-point weights from the
host, one gather and multiply-add per filter tap, each of the two passes rounded and clipped to uint8 as Pillow does.
"""

from __future__ import annotations

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared.pil_resize_host import PIL_BITS, pil_taps

__all__ = ["pil_bilinear"]


def pil_bilinear(x: mx.array, size: tuple[int, int]) -> mx.array:
    """Pillow `Image.resize(BILINEAR)` of an int32 `[B, H, W, C]` array of values 0..255 to `size` (H, W), int32.

    Vertical pass first only when the height shrinks by more than twice the width's reduction (as `pil_resize_host`).
    """
    (h, w), (nh, nw) = x.shape[1:3], size
    passes = [(2, w, nw), (1, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    for axis, n_in, n_out in passes:
        if n_in == n_out:
            continue
        idx, k = pil_taps(n_in, n_out)
        shape = (1, 1, n_out, 1) if axis == 2 else (1, n_out, 1, 1)  # noqa: PLR2004 - the columns pass
        acc = mx.array(1 << (PIL_BITS - 1), dtype=mx.int32)
        for j in range(idx.shape[1]):
            weight = mx.array(np.ascontiguousarray(k[:, j])).reshape(shape)
            acc = acc + mx.take(x, mx.array(idx[:, j].astype(np.int32)), axis=axis) * weight
        x = mx.clip(acc >> PIL_BITS, 0, 255)
    return x
