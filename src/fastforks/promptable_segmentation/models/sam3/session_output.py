"""Resolve a forward SAM 3.1 session's confirmed instances with bounded pending output."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class PendingFrame:
    """Visible candidates and packed masks kept during delayed confirmation."""

    ids: np.ndarray
    scores: np.ndarray
    ranks: np.ndarray
    masks: np.ndarray  # foreground bitsets packed along width
    size: tuple[int, int]

    @classmethod
    def empty(cls, size: tuple[int, int]) -> PendingFrame:
        """Create an empty frame with its original spatial dimensions."""
        h, w = size
        return cls(
            np.empty(0, np.int64),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            np.empty((0, h, (w + 7) // 8), np.uint8),
            size,
        )

    def resolve(self, keep: np.ndarray) -> dict[str, torch.Tensor]:
        """Get boxes before enforcing exclusivity, as in the released session predictor."""
        h, w = self.size
        kept = np.flatnonzero(keep & self.masks.any(axis=(1, 2)))
        ids, scores, ranks = self.ids[kept], self.scores[kept], self.ranks[kept]
        packed = self.masks[kept]
        boxes = np.empty((len(kept), 4), dtype=np.float32)
        # Stable descending score gives tied overlapping pixels to the earlier object.
        # Zero is the predictor's background score, so zero-score objects own no pixels.
        occupied = np.zeros((h, (w + 7) // 8), dtype=np.uint8)
        for i in np.argsort(-ranks, kind="stable"):
            part = np.asarray(packed[i], dtype=np.uint8)
            rows = np.flatnonzero(part.any(axis=1))
            columns = np.flatnonzero(np.unpackbits(np.bitwise_or.reduce(part, axis=0, keepdims=True), count=w))
            # Meta's multiplex predictor uses torchvision masks_to_boxes, whose
            # extrema are pixel centers even for a single-pixel mask.
            x0, x1 = columns[0], columns[-1]
            y0, y1 = rows[0], rows[-1]
            boxes[i] = x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h
            if ranks[i] > 0:
                visible = part & ~occupied
                occupied |= part
                packed[i] = visible
            else:
                packed[i].fill(0)
        return {
            "ids": torch.from_numpy(ids),
            "scores": torch.from_numpy(scores),
            "boxes_xywh": torch.from_numpy(boxes),
            "masks": torch.from_numpy(np.unpackbits(packed, axis=-1, count=w).view(np.bool_)),
        }
