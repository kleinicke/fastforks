"""Depth Pro's sizes and window index tables: torch-free (the MLX runner imports them).

The encoder crops 35 overlapping 384x384 windows from a 3-level image pyramid; `tables` is the row index that gathers
their tokens from the per-level patch embeddings and the one that merges the token maps again.
"""

from __future__ import annotations

import math

import numpy as np

SIZE = 1536  # network input side
WINDOW = 384  # ViT input side
PATCH = 16
GRID = WINDOW // PATCH  # 24 tokens per window side
HOOKS = (5, 11)  # patch encoder blocks whose outputs feed the two highest-resolution levels
DIMS = (256, 512, 1024, 1024)  # encoder feature dims
DEC = 256  # decoder features
MIN_INV, MAX_INV = 1e-4, 1e4  # fixed: upstream infer's inverse-depth clamp


def _window_rows(steps: int, stride: int, grid: int) -> np.ndarray:
    """`[steps^2, GRID^2]` rows of a `grid x grid` token map covered by each window, in upstream `split` order."""
    out = []
    for j in range(steps):
        for i in range(steps):
            r = np.arange(GRID) + j * stride
            c = np.arange(GRID) + i * stride
            out.append((r[:, None] * grid + c[None, :]).flatten())
    return np.stack(out)


def _merge(x: np.ndarray, padding: int) -> np.ndarray:
    """Upstream `DepthProEncoder.merge` for one image: `[steps^2, ..., h, w]` windows -> one map."""
    steps = math.isqrt(x.shape[0])
    rows = []
    for j in range(steps):
        row = []
        for i in range(steps):
            t = x[j * steps + i]
            t = t[..., padding if j else 0 : -padding if j != steps - 1 else None, :]
            row.append(t[..., padding if i else 0 : -padding if i != steps - 1 else None])
        rows.append(np.concatenate(row, -1))
    return np.concatenate(rows, -2)


def tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Index tables `(tok, m0, m1, m2)` (int64) of the window gather and the merges.

    `tok [35, 576]`: window token rows into the stacked per-level patch embeddings; `m0 [96, 96]`, `m1 [48, 48]`,
    `m2 [24, 24]`: merged maps as rows of the `[35 * 577, C]` encoder output (cls tokens included).
    """
    g0, g1, g2 = SIZE // PATCH, SIZE // 2 // PATCH, SIZE // 4 // PATCH
    w0 = _window_rows(5, WINDOW * 3 // 4 // PATCH, g0)  # overlap 0.25
    w1 = _window_rows(3, WINDOW // 2 // PATCH, g1) + g0 * g0  # overlap 0.5
    w2 = _window_rows(1, 0, g2) + g0 * g0 + g1 * g1
    n = len(w0) + len(w1) + len(w2)
    rows = np.arange(n * (GRID * GRID + 1)).reshape(n, GRID * GRID + 1)[:, 1:].reshape(n, GRID, GRID)
    m0 = _merge(rows[: len(w0)], 3)
    m1 = _merge(rows[len(w0) : len(w0) + len(w1)], 6)
    return np.concatenate([w0, w1, w2]), m0, m1, rows[-1]
