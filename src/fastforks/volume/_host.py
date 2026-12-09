"""The host side of nnU-Net inference in NumPy: the pieces of `_nnunet` / `_resample` an MLX run needs, without torch.

Each function gives the bits of its PyTorch twin (`_nnunet.gaussian`, `_pad`, `_normalise`, `_resample`,
`TotalSegmentator`'s `zoom_linear` / `zoom_nearest`), checked against it by `tests/test_volume_host.py`:

* `zoom_linear` is `torch.nn.functional.interpolate(mode="trilinear", align_corners=True)` in float64: PyTorch's CPU
  kernel evaluates one axis after the other (depth outermost, width innermost) as `fma(t0, w0, t1 * w1)`; NumPy has no
  fused multiply-add, so `_fma` emulates it exactly (the rounding decides which side of an integer a truncated value
  lands on).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import WeightsError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.volume._plan import Norm

__all__ = ["ct_normalise", "fma", "gaussian", "nonzero_box", "pad", "zoom_linear", "zoom_nearest"]

_SPLIT = 134217729.0  # 2**27 + 1 (Veltkamp)


def gaussian(patch: Sequence[int]) -> np.ndarray:
    """`_nnunet.gaussian` on the CPU: nnU-Net's importance map: float16, max 10, zeros raised to the smallest value."""
    axes = []
    for n in patch:
        sigma, c = n / 8, n // 2
        radius = int(4 * sigma + 0.5)
        x = np.arange(n, dtype=np.float64) - c
        w = np.exp(-0.5 * (np.arange(-radius, radius + 1, dtype=np.float64) / sigma) ** 2)
        w /= w.sum()
        axes.append(np.where(np.abs(x) <= radius, w[np.clip((x + radius).astype(np.int64), 0, 2 * radius)], 0.0))
    g = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    g16 = (g / (g.max() / 10)).astype(np.float16)
    zero = g16 == 0
    if zero.any():
        g16[zero] = g16[~zero].min()
    return g16


def nonzero_box(x: np.ndarray) -> tuple[slice, ...]:
    """nnU-Net's `crop_to_nonzero` box of the channels `[C, D, H, W]` (all of the volume if it is empty)."""
    nz = (x != 0).any(axis=0)
    out = []
    for d, n in enumerate(nz.shape):
        hit = np.flatnonzero(nz.any(axis=tuple(a for a in range(nz.ndim) if a != d)))
        out.append(slice(int(hit[0]), int(hit[-1]) + 1) if hit.size else slice(0, n))
    return tuple(out)


def ct_normalise(x: np.ndarray, norms: Sequence[Norm]) -> np.ndarray:
    """`_nnunet._normalise` of CT channels: clip to the percentiles, subtract the mean, divide by the std (float32)."""
    out = np.empty(x.shape, np.float32)
    for c, n in enumerate(norms):
        if n.scheme != "CTNormalization":
            msg = f"normalisation {n.scheme!r} has no host implementation"
            raise WeightsError(msg)
        np.clip(x[c], np.float32(n.lower), np.float32(n.upper), out=out[c])
        out[c] -= np.float32(n.mean)
        out[c] /= np.float32(max(n.std, 1e-8))
    return out


def pad(x: np.ndarray, patch: Sequence[int]) -> tuple[np.ndarray, tuple[slice, ...]]:
    """`_nnunet._pad`: zeros up to the patch size (the odd voxel above) and the slices back."""
    pads, keep = [(0, 0)], []
    for n, k in zip(x.shape[1:], patch, strict=True):
        diff = max(k - n, 0)
        lo = diff // 2
        pads.append((lo, diff - lo))
        keep.append(slice(lo, lo + n))
    return (np.pad(x, pads) if any(p != (0, 0) for p in pads) else x), tuple(keep)


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _split(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = _SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def fma(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """`a * b + c` rounded once, in float64 (Boldo and Melquiond: exact product, round-to-odd, one rounding).

    Finite values well inside the float64 range (no overflow, no subnormals).
    """
    a, b, c = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64), np.asarray(c, np.float64))
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    pl = ((ah * bh - p) + ah * bl + al * bh) + al * bl  # the error of the product: a * b = p + pl
    th, tl = _two_sum(c, p)
    v, r = _two_sum(tl, pl)  # round to odd: an inexact sum with an even last bit moves to the neighbour towards r
    # the neighbour in bits (a third of the whole function with `np.nextafter`): one step towards zero where r points
    # there, then the last bit set
    u, inexact = v.view(np.int64), r != 0
    toward_zero = (u ^ r.view(np.int64)) < 0
    toward_zero &= inexact
    n = u - toward_zero
    n |= inexact
    v = n.view(np.float64)
    return th + v


def _axis(n: int, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PyTorch's `align_corners=True` source indices and weights along one axis, from `n` to `m`."""
    scale = (n - 1) / (m - 1) if m > 1 else 0.0
    src = scale * np.arange(m, dtype=np.float64)
    i0 = np.minimum(np.floor(src).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w1 = np.clip(src - i0, 0.0, 1.0)
    return i0, i1, 1.0 - w1, w1


def _lerp(x: np.ndarray, axis: int, tab: tuple[np.ndarray, ...]) -> np.ndarray:
    i0, i1, w0, w1 = tab
    shape = [1] * x.ndim
    shape[axis] = -1
    t0, t1 = np.take(x, i0, axis=axis), np.take(x, i1, axis=axis)
    return fma(t0, w0.reshape(shape), t1 * w1.reshape(shape))


def zoom_linear(x: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """`TotalSegmentator.zoom_linear`: `scipy.ndimage.zoom(x, order=1)` to `shape`, truncated to integers (float32)."""
    d, h, w = shape
    tz, ty, tx = (_axis(n, m) for n, m in zip(x.shape, shape, strict=True))
    out = np.empty((d, h, w), np.float32)
    cache: dict[int, np.ndarray] = {}

    def plane(k: int) -> np.ndarray:  # one input plane resampled along width, then height
        if k not in cache:
            if len(cache) > 1:  # keep the two newest planes
                del cache[next(iter(cache))]
            cache[k] = _lerp(_lerp(x[k].astype(np.float64), 1, tx), 0, ty)
        return cache[k]

    for z in range(d):
        i0, i1 = int(tz[0][z]), int(tz[1][z])
        out[z] = np.trunc(fma(plane(i0), tz[2][z], plane(i1) * tz[3][z]))
    return out


def zoom_nearest(x: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """`TotalSegmentator.zoom_nearest`: `scipy.ndimage.zoom(x, order=0)`: index `floor(o * (n - 1) / (m - 1) + 0.5)`."""
    source = x.shape
    # shrinking axes first; among equal ratios the innermost first (its gather on the small array, then rows, planes)
    for axis, m in sorted(enumerate(shape), key=lambda item: (item[1] / source[item[0]], -item[0])):
        n = source[axis]
        if n == m:
            continue
        scale = (n - 1) / (m - 1) if m > 1 else 0.0
        idx = np.clip(np.floor(np.arange(m, dtype=np.float64) * scale + 0.5).astype(np.int64), 0, n - 1)
        x = np.take(x, idx, axis=axis)
    return x
