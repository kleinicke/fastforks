"""RF-DETR parameters and constants (card `[params]`, `[options]`): no PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fastforks.shared.rfdetr.build import Arch

__all__ = ["MEAN", "STD", "UNUSED_IDS", "Params", "class_map"]

MEAN = (0.485, 0.456, 0.406)  # fixed: upstream ImageNet RGB normalization
STD = (0.229, 0.224, 0.225)  # fixed: upstream ImageNet RGB normalization
UNUSED_IDS = (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)  # fixed: COCO category ids without a class (1..90)


@dataclass(frozen=True)
class Params(Arch):
    """Card architecture plus the public options."""

    score_threshold: float
    max_detections: int


def class_map(num_ids: int) -> np.ndarray:
    """COCO category id (index) -> `coco-80` label; -1 for id 0 and the unused ids."""
    out, nxt = np.full(num_ids, -1, np.int64), 0
    for i in range(1, min(num_ids, 91)):
        if i not in UNUSED_IDS:
            out[i], nxt = nxt, nxt + 1
    return out
