"""NumPy helpers of one-stage pose / face runners that compute on arrays (no torch)."""

from __future__ import annotations

import numpy as np

__all__ = ["nms"]

_BLOCK = 256  # rows of the overlap matrix per step: n x n float pairs at low thresholds are 100s of MB


def nms(boxes: np.ndarray, iou: float, eps: float = 0.0) -> np.ndarray:
    """Indices greedy NMS keeps of `[n, 4]` boxes sorted best first.

    A box goes if a kept one overlaps it by more than `iou`; `eps` bounds the union area below.
    """
    n = boxes.shape[0]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    over = np.zeros((n, n), bool)
    for s in range(0, n, _BLOCK):
        b, a = boxes[s : s + _BLOCK], area[s : s + _BLOCK, None]
        wh = np.minimum(b[:, None, 2:], boxes[None, :, 2:]) - np.maximum(b[:, None, :2], boxes[None, :, :2])
        overlap = np.clip(wh, 0, None).prod(-1)
        over[s : s + _BLOCK] = overlap / np.maximum(a + area[None] - overlap, eps) > iou
    gone = np.zeros(n, bool)
    keep = []
    for i in range(n):
        if not gone[i]:
            keep.append(i)
            gone |= over[i]
    return np.array(keep, np.int64)
