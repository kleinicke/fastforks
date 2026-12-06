"""OpenCV's 8-bit `INTER_LINEAR` resize in NumPy, bit-exact (`_cv2_resize` without torch)."""

from __future__ import annotations

import functools

import numpy as np

__all__ = ["cv2_linear_host", "taps"]

COEF_BITS = 11  # fixed: OpenCV INTER_RESIZE_COEF_BITS
_AREA_FAST = 2  # fixed: OpenCV resizes an exact 2x shrink with INTER_LINEAR as 2 x 2 area means


@functools.lru_cache(maxsize=64)
def taps(n_in: int, n_out: int, *, rows: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Left / right source indices `[n_out]` (int64) and their 11-bit weights (int32) along one axis."""
    scale = n_in / n_out  # double, as OpenCV's `1. / inv_scale`
    f = ((np.arange(n_out, dtype=np.float64) + 0.5) * scale - 0.5).astype(np.float32)
    s = np.floor(f).astype(np.int64)
    f = f - s.astype(np.float32)
    if not rows:
        low, high = s < 0, s >= n_in - 1
        f[low | high] = 0.0
        s[low] = 0
        s[high] = n_in - 1
    one = np.float32(1 << COEF_BITS)
    a0 = np.rint((np.float32(1.0) - f) * one).astype(np.int32)  # cvRound: to nearest, ties to even
    a1 = np.rint(f * one).astype(np.int32)
    return np.clip(s, 0, n_in - 1), np.clip(s + 1, 0, n_in - 1), a0, a1


def cv2_linear_host(x: np.ndarray, h: int, w: int, scale: float = 1.0) -> np.ndarray:
    """`cv2.resize` (INTER_LINEAR) of `[B, C, H, W]` 8-bit levels to `h x w`; uint8 levels.

    `x` is uint8, or float whose values times `scale` round to the levels (as `_cv2_resize.cv2_linear`).
    """
    hin, win = x.shape[-2:]

    def levels(t: np.ndarray) -> np.ndarray:
        if np.issubdtype(t.dtype, np.floating):
            return np.rint(t * np.asarray(scale, t.dtype)).astype(np.int32)
        return t.astype(np.int32)

    if (hin, win) == (h, w):
        return levels(x).astype(np.uint8)
    if hin == _AREA_FAST * h and win == _AREA_FAST * w:
        v = (
            levels(x[..., 0::2, 0::2])
            + levels(x[..., 0::2, 1::2])
            + levels(x[..., 1::2, 0::2])
            + levels(x[..., 1::2, 1::2])
        )
        return ((v + 2) >> 2).astype(np.uint8)
    x0, x1, a0, a1 = taps(win, w, rows=False)
    _, _, b0, b1 = taps(hin, h, rows=True)
    used, at0, at1 = _rows(hin, h)
    # the horizontal pass once per source row either vertical tap reads (an upscale reads each row about twice)
    src = x[..., used, :]
    r = levels(src[..., x0]) * a0
    r += levels(src[..., x1]) * a1
    r >>= 4
    out = np.take(r, at0, axis=-2)  # `take` is 4x faster than fancy indexing on this axis
    out *= b0[:, None]
    out >>= 16
    low = np.take(r, at1, axis=-2)
    low *= b1[:, None]
    low >>= 16
    out += low
    out += 2
    return (out >> 2).astype(np.uint8)


@functools.lru_cache(maxsize=64)
def _rows(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The source rows either vertical tap reads (sorted) and where each output row's two taps are among them."""
    y0, y1, _, _ = taps(n_in, n_out, rows=True)
    used, inverse = np.unique(np.concatenate((y0, y1)), return_inverse=True)
    return used, inverse[: len(y0)], inverse[len(y0) :]
