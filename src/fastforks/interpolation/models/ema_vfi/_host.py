"""EMA-VFI's window constants in NumPy (the MLX runner imports no PyTorch): the same values as `model._mask` etc."""

from __future__ import annotations

import numpy as np


def _linspace(n: int) -> np.ndarray:
    """`torch.linspace(-1, 1, n)` in float32: the step from each end, as torch computes it."""
    if n == 1:
        return np.full(1, -1.0, np.float32)
    step = float(np.float32(2.0) / np.float32(n - 1))
    i = np.arange(n)
    lo = -1.0 + i.astype(np.float64) * step  # a fused multiply-add: one rounding, here the cast to float32
    hi = 1.0 - (n - 1 - i).astype(np.float64) * step
    return np.where(i < n // 2, lo, hi).astype(np.float32)


def _partition(x: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Upstream `window_partition` of `[1, H, W, C]`: `[nW, N, C]`."""
    _, h, w, c = x.shape
    x = x.reshape(1, h // window[0], window[0], w // window[1], window[1], c)
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, window[0] * window[1], c)


def _regions(h: int, w: int, hs: tuple[slice, ...], ws: tuple[slice, ...]) -> np.ndarray:
    m = np.zeros((1, h, w, 1), np.float32)
    for i, a in enumerate(hs):
        for j, b in enumerate(ws):
            m[:, a, b, :] = i * len(ws) + j
    return m


def _pairs(regions: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    mw = _partition(regions, window)[..., 0]
    return (mw[:, None, :] - mw[:, :, None] != 0).astype(np.float32)


def _mask(h: int, w: int, window: tuple[int, int], shift: tuple[int, int]) -> np.ndarray | None:
    ph, pw = -h % window[0], -w % window[1]
    hp, wp = h + ph, w + pw
    pad = None
    if ph or pw:
        hs = (slice(0, ph // 2), slice(ph // 2, h + ph // 2), slice(h + ph // 2, None))
        ws = (slice(0, pw // 2), slice(pw // 2, w + pw // 2), slice(w + pw // 2, None))
        pad = _pairs(_regions(hp, wp, hs, ws), window)
    if not (shift[0] or shift[1]):
        return None if pad is None else pad * np.float32(-100.0)
    hs = (slice(0, -window[0]), slice(-window[0], -shift[0]), slice(-shift[0], None))
    ws = (slice(0, -window[1]), slice(-window[1], -shift[1]), slice(-shift[1], None))
    m = _pairs(_regions(hp, wp, hs, ws), window)
    if pad is not None:
        m = np.maximum(m, pad)
    return m * np.float32(-100.0)


def window_constants(window: int, h: int, w: int, shift: int) -> tuple[np.ndarray, np.ndarray | None]:
    """The position windows `[nW, N, 2]` and the attention mask `[nW, N, N]` (or None) of one block."""
    win, sh = (window, window), (shift, shift)
    gx = np.broadcast_to(_linspace(w).reshape(1, 1, w), (1, h, w))
    gy = np.broadcast_to(_linspace(h).reshape(1, h, 1), (1, h, w))
    cor = np.stack((gx, gy), -1)
    ph, pw = -h % window, -w % window
    if ph or pw:
        cor = np.pad(cor, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
    if shift:
        cor = np.roll(cor, (-shift, -shift), (1, 2))
    return np.ascontiguousarray(_partition(cor, win)), _mask(h, w, win, sh)
