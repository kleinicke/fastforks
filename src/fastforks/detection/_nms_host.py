"""Class-wise NMS in NumPy (torch-free runners)."""

from __future__ import annotations

import numpy as np

from fastforks.pose._host import nms

__all__ = ["batched_nms"]


def batched_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou: float) -> np.ndarray:
    """Indices class-wise NMS keeps, best score first (torchvision's `batched_nms`)."""
    order = np.argsort(-scores, kind="stable")
    kept = []
    for c in np.unique(labels):
        sub = order[labels[order] == c]  # this class, best first
        kept.append(sub[nms(boxes[sub], iou)])
    keep = np.concatenate(kept) if kept else np.zeros(0, np.int64)
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    return keep[np.argsort(rank[keep], kind="stable")]


def top_k_stable(values: np.ndarray, k: int) -> np.ndarray:
    """`np.argsort(-values, kind="stable")[:k]` for a 1-D array, without sorting all of it.

    The k-th largest value bounds a candidate set (every value at least that large, ties included, in index order);
    a stable sort of just those gives the same order and the same tie-breaking. NaNs fall back to the full sort.
    """
    if k >= values.size or np.isnan(values).any():
        return np.argsort(-values, kind="stable")[:k]
    neg = -values
    cand = np.flatnonzero(neg <= np.partition(neg, k - 1)[k - 1])
    return cand[np.argsort(neg[cand], kind="stable")[:k]]
