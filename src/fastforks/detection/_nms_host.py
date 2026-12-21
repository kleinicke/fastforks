"""Class-wise NMS in NumPy (torch-free runners)."""

from __future__ import annotations

import numpy as np

from fastforks.pose._host import nms
from fastforks.shared.ranking import top_k_stable

__all__ = ["batched_nms", "top_k_stable"]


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
