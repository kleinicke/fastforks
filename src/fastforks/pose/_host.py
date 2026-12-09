"""NumPy helpers of one-stage pose / face runners that compute on arrays (no torch)."""

from __future__ import annotations

import numpy as np

__all__ = ["nms"]


def nms(boxes: np.ndarray, iou: float, eps: float = 0.0) -> np.ndarray:
    """Indices greedy NMS keeps of `[n, 4]` boxes sorted best first.

    A box goes if a kept one overlaps it by more than `iou`; `eps` bounds the union area below. Each kept box is
    compared with the boxes still alive after it (never an `n x n` matrix: a RPN's 1000 proposals keep a fraction).
    """
    n = boxes.shape[0]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    alive = np.ones(n, bool)
    keep = []
    for i in range(n):
        if not alive[i]:
            continue
        keep.append(i)
        rest = np.flatnonzero(alive[i + 1 :]) + (i + 1)
        if rest.size:
            other = boxes[rest]
            wh = np.minimum(boxes[i, None, 2:], other[:, 2:]) - np.maximum(boxes[i, None, :2], other[:, :2])
            overlap = np.clip(wh, 0, None).prod(-1)
            alive[rest[overlap / np.maximum(area[i] + area[rest] - overlap, eps) > iou]] = False
    return np.array(keep, np.int64)
