"""Stable NumPy top-k for single score vectors and batches of rows."""

from __future__ import annotations

import numpy as np

_PARTIAL_MIN = 2048  # avoid partition overhead on small NumPy batches


def _vector(values: np.ndarray, k: int) -> np.ndarray:
    """`np.argsort(-values, kind="stable")[:k]` for a 1-D array, without sorting all of it.

    The k-th largest value bounds a candidate set (every value at least that large, ties included, in index order);
    a stable sort of just those gives the same order and the same tie-breaking. NaNs fall back to the full sort.
    """
    if k >= values.size or np.isnan(values).any():
        return np.argsort(-values, kind="stable")[:k]
    neg = -values
    cand = np.flatnonzero(neg <= np.partition(neg, k - 1)[k - 1])
    return cand[np.argsort(neg[cand], kind="stable")[:k]]


def top_k_stable(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores on the last axis, taking lower indices first on ties."""
    if k <= 0 or scores.ndim not in {1, 2} or scores.shape[-1] < max(128, 4 * k):
        return np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    if scores.ndim == 1:
        return _vector(scores, k)
    if scores.shape[0] == 1:
        return _vector(scores[0], k)[None]
    if scores.size < _PARTIAL_MIN:
        return np.argsort(-scores, axis=1, kind="stable")[:, :k]
    candidates = np.argpartition(-scores, k, axis=1)[:, : k + 1].copy()
    # The first k elements are unordered. Sort by row first to preserve ties inside the selection.
    indices = np.sort(candidates[:, :k], axis=1)
    selected = np.take_along_axis(scores, indices, 1)
    order = np.argsort(-selected, axis=1, kind="stable")
    result = np.take_along_axis(indices, order, 1)
    # A tie across the boundary can change which rows partition selected.
    extra = np.take_along_axis(scores, candidates[:, k:], 1)[:, 0]
    last = selected.min(axis=1)
    ambiguous = (extra == last) | np.isnan(last)
    if ambiguous.any():
        tied = scores if ambiguous.all() else scores[ambiguous]
        result[ambiguous] = np.argsort(-tied, axis=1, kind="stable")[:, :k]
    return result
