"""`fastforks.shared.topdown`'s person crop in NumPy (the array runners: no torch).

The same values as `crop_boxes`, `fixed` and `crop` there (module docstring of `shared.topdown`), computed in float32
on the host; `dark_step` has no twin here yet.
"""

from __future__ import annotations

import numpy as np

from . import AB_BITS, PADDING, WARP_BITS


def crop_boxes(boxes: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(centres `[P, 2]`, crop sizes `[P, 2]` w, h in pixels) of float32 `x0, y0, x1, y1` boxes for a net."""
    wh = (boxes[:, 2:] - boxes[:, :2]) * np.float32(PADDING)
    centre = (boxes[:, :2] + boxes[:, 2:]) * np.float32(0.5)
    aspect = np.float32(width / height)
    w, h = wh[:, 0], wh[:, 1]
    wide = w > h * aspect
    return centre, np.stack([np.where(wide, w, h * aspect), np.where(wide, w / aspect, h)], 1).astype(np.float32)


def fixed(offset: np.ndarray, step: np.ndarray, n: int) -> np.ndarray:
    """Source coordinates `offset + step * i` (i < n) as OpenCV `warpAffine` rounds a column: 1/1024, then 1/32."""
    i = np.arange(n, dtype=np.float32)
    one = np.float32(1 << AB_BITS)
    q = np.round(offset[:, None] * one) + np.round(step[:, None] * i * one)
    shift = 1 << (AB_BITS - WARP_BITS)
    return (np.floor((q + shift // 2) / shift) / (1 << WARP_BITS)).astype(np.float32)


def crop(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> np.ndarray:
    """Crops `[P, 3, height, width]` in 0..255 (integers) of `image` `[1, 3, H, W]` in [0, 1]."""
    ih, iw = image.shape[-2:]
    s = size[:, 0] / np.float32(width)
    x = fixed(centre[:, 0] - s * np.float32(width / 2), s, width)  # [P, w]
    y = fixed(centre[:, 1] - s * np.float32(height / 2), s, height)  # [P, h]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    pixels = image[0].reshape(3, -1)
    out = np.zeros((3, centre.shape[0], height, width), dtype=np.float32)
    for dy, ty in ((0, 1 - fy), (1, fy)):
        yy = y0 + dy
        wy = (ty * ((yy >= 0) & (yy < ih)))[:, :, None]
        row = np.clip(yy, 0, ih - 1).astype(np.int64)[:, :, None] * iw
        for dx, tx in ((0, 1 - fx), (1, fx)):
            xx = x0 + dx
            wx = (tx * ((xx >= 0) & (xx < iw)))[:, None, :]
            idx = row + np.clip(xx, 0, iw - 1).astype(np.int64)[:, None, :]  # [P, h, w]
            out += np.round(pixels[:, idx].astype(np.float32) * 255) * (wy * wx)
    return np.floor(out.transpose(1, 0, 2, 3) + 0.5)
