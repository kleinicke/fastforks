"""M-LSD's line decoding and drawing in NumPy (the twin of `model.decode` / `model.draw`; no torch)."""

from __future__ import annotations

import numpy as np

from fastforks.shared.ranking import top_k_stable

from .params import TOPK

__all__ = ["decode", "draw"]

_Y_BITS = 8  # OpenCV's outcode: the bits of 4 (above) and 8 (below) mark the y side


def _max_pool3(x: np.ndarray) -> np.ndarray:
    """3x3 max pooling, stride 1, padding 1, of `[B, h, w]`."""
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    h, w = x.shape[1:]
    out = x
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, p[:, dy : dy + h, dx : dx + w])
    return out


def decode(maps: np.ndarray, thr_v: float, thr_d: float) -> tuple[np.ndarray, np.ndarray]:
    """Upstream `pred_lines`' decoding: `[B, 9, h, w]` -> segments `[B, K, 4]` float64 and `keep` `[B, K]`."""
    b, _, h, w = maps.shape
    maps = maps.astype(np.float32, copy=False)
    heat = 1 / (1 + np.exp(-maps[:, 0]))
    heat = heat * (_max_pool3(heat) == heat)
    k = min(TOPK, h * w)
    idx = top_k_stable(heat.reshape(b, -1), k)
    scores = np.take_along_axis(heat.reshape(b, -1), idx, 1)
    disp = np.take_along_axis(maps[:, 1:5].reshape(b, 4, -1), idx[:, None, :], 2).transpose(0, 2, 1)  # [B, K, 4]
    dist = np.sqrt(np.square(disp[..., :2] - disp[..., 2:]).sum(-1))
    keep = (scores > thr_v) & (dist > thr_d)
    xy = np.tile(np.stack((idx % w, idx // w), -1), (1, 1, 2))
    return 2 * (xy.astype(np.float64) + disp.astype(np.float64)), keep


def _clip(seg: np.ndarray, h: int, w: int) -> tuple[np.ndarray, ...]:
    """OpenCV `clipLine` of int64 segments `[N, 4]` (its double divisions truncated) -> x1, y1, x2, y2, inside."""
    x1, y1, x2, y2 = (seg[:, i].copy() for i in range(4))
    right, bottom = w - 1, h - 1

    def code(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x < 0) * 1 + (x > right) * 2 + (y < 0) * 4 + (y > bottom) * 8

    def move(a: np.ndarray, a0: np.ndarray, b0: np.ndarray, db: np.ndarray, da: np.ndarray) -> np.ndarray:
        """OpenCV's `b0 + (int64)((double)(a - a0) * db / da)`."""
        return b0 + np.trunc((a - a0).astype(np.float64) * db.astype(np.float64) / da.astype(np.float64)).astype(
            np.int64
        )

    def shared_outside() -> np.ndarray:
        return (
            ((x1 < 0) & (x2 < 0))
            | ((x1 > right) & (x2 > right))
            | ((y1 < 0) & (y2 < 0))
            | ((y1 > bottom) & (y2 > bottom))
        )

    c1, c2 = code(x1, y1), code(x2, y2)
    todo = ~shared_outside() & ((c1 != 0) | (c2 != 0))
    m = todo & ((y1 < 0) | (y1 > bottom))
    a = np.where(c1 < _Y_BITS, 0, bottom)
    x1, y1 = np.where(m, move(a, y1, x1, x2 - x1, np.where(m, y2 - y1, 1)), x1), np.where(m, a, y1)
    c1 = np.where(m, (x1 < 0) * 1 + (x1 > right) * 2, c1)
    m = todo & ((y2 < 0) | (y2 > bottom))
    a = np.where(c2 < _Y_BITS, 0, bottom)
    x2, y2 = np.where(m, move(a, y2, x2, x2 - x1, np.where(m, y2 - y1, 1)), x2), np.where(m, a, y2)
    c2 = np.where(m, (x2 < 0) * 1 + (x2 > right) * 2, c2)
    todo = todo & ~shared_outside() & ((c1 != 0) | (c2 != 0))
    m = todo & (c1 != 0)
    a = np.where(c1 == 1, 0, right)
    x1, y1, c1 = (
        np.where(m, a, x1),
        np.where(m, move(a, x1, y1, y2 - y1, np.where(m, x2 - x1, 1)), y1),
        np.where(m, 0, c1),
    )
    m = todo & (c2 != 0)
    a = np.where(c2 == 1, 0, right)
    x2, y2, c2 = (
        np.where(m, a, x2),
        np.where(m, move(a, x2, y2, y2 - y1, np.where(m, x2 - x1, 1)), y2),
        np.where(m, 0, c2),
    )
    return x1, y1, x2, y2, (c1 == 0) & (c2 == 0)


def draw(seg: np.ndarray, keep: np.ndarray, h: int, w: int) -> np.ndarray:
    """`cv2.line(thickness=1, LINE_8)` of int64 segments `[B, K, 4]` (where `keep`) -> `[B, h, w]` float32 0 / 1."""
    b, k = keep.shape
    x1, y1, x2, y2, inside = _clip(seg.reshape(-1, 4).astype(np.int64), h, w)
    swap = x2 < x1
    x1, x2, y1, y2 = np.where(swap, x2, x1), np.where(swap, x1, x2), np.where(swap, y2, y1), np.where(swap, y1, y2)
    dx, dy = x2 - x1, y2 - y1
    sy = np.where(dy < 0, -1, 1)[:, None]
    dy = np.abs(dy)
    ymaj = (dy > dx)[:, None]
    big, small = np.maximum(dx, dy)[:, None], np.minimum(dx, dy)[:, None]
    step = np.arange(max(h, w))[None]
    num = 2 * small * step - big
    minor = np.where(num > 0, -((-num) // (2 * np.maximum(big, 1))), 0)
    px = x1[:, None] + np.where(ymaj, minor, step)
    py = y1[:, None] + sy * np.where(ymaj, step, minor)
    valid = (step <= big) & (inside & keep.reshape(-1))[:, None]
    image = np.repeat(np.arange(b), k)[:, None]
    flat = np.where(valid, (image * h + np.clip(py, 0, h - 1)) * w + np.clip(px, 0, w - 1), b * h * w)
    out = np.zeros(b * h * w + 1, np.float32)
    out[flat.ravel()] = 1
    return out[:-1].reshape(b, h, w)
