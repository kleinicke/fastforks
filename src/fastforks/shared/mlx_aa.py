"""PyTorch's antialiased resize weights in NumPy (split out of `mlx_graph`, which imports torch)."""

from __future__ import annotations

import numpy as np


def _cubic(t: np.ndarray) -> np.ndarray:
    """PyTorch's bicubic filter (a = -0.5)."""
    t = np.abs(t)
    near = ((1.5 * t - 2.5) * t) * t + 1.0
    far = (((-0.5 * t + 2.5) * t) - 4.0) * t + 2.0
    return np.where(t < 1.0, near, np.where(t < 2.0, far, 0.0))  # noqa: PLR2004


def _aa_matrix(
    inp: int,
    out: int,
    align: bool,  # noqa: FBT001
    scale: float | None,
    *,
    cubic: bool = False,
) -> np.ndarray:
    """`[out, inp]` weights of PyTorch's antialiased bilinear / bicubic resize along one axis (normalised).

    `align_corners` changes the step only (`(inp - 1) / (out - 1)`, 0 for one output sample): PyTorch keeps the
    half-pixel centre `step * (i + 0.5)` and the same window for it (`_compute_indices_min_size_weights_aa`).
    """
    aligned = (inp - 1) / (out - 1) if out > 1 else 0.0
    s = aligned if align else (1.0 / scale if scale and scale > 0 else inp / out)
    support = max(s, 1.0) * (2.0 if cubic else 1.0)
    inv = 1.0 / s if s >= 1.0 else 1.0
    c = s * (np.arange(out) + 0.5)
    lo = np.maximum((c - support + 0.5).astype(np.int64), 0)  # `int()` truncates toward zero, as `astype` does
    hi = np.minimum((c + support + 0.5).astype(np.int64), inp)
    n = hi - lo
    m = np.zeros((out, inp), dtype=np.float64)
    # Rows of equal window length are one 2-D block: the same elementwise weights, and the same per-row sum (a
    # contiguous last-axis reduction is the 1-D `w.sum()` of one row), so the result equals the row-by-row loop.
    for length in np.unique(n[n > 0]):
        rows = np.flatnonzero(n == length)
        idx = lo[rows, None] + np.arange(length)[None, :]
        t = (idx - c[rows, None] + 0.5) * inv
        w = _cubic(t) if cubic else np.maximum(0.0, 1.0 - np.abs(t))
        total = w.sum(axis=1)
        ok = total > 0.0
        w[ok] /= total[ok, None]
        w[~ok] = 0.0
        m[rows[:, None], idx] = w
    return m.astype(np.float32)
