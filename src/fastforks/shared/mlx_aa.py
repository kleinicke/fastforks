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
    m = np.zeros((out, inp), dtype=np.float64)
    for i in range(out):
        c = s * (i + 0.5)
        lo = max(int(c - support + 0.5), 0)
        hi = min(int(c + support + 0.5), inp)
        t = (np.arange(lo, hi) - c + 0.5) * inv
        w = _cubic(t) if cubic else np.maximum(0.0, 1.0 - np.abs(t))
        m[i, lo:hi] = w / w.sum() if w.sum() > 0 else 0.0
    return m.astype(np.float32)
