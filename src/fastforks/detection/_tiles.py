"""Overlapping image windows and class-wise duplicate removal for box detectors."""

from __future__ import annotations

import math
import numbers
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.image import _as_tensor, is_batch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastforks._core.image import ImageLike
    from fastforks.detection._api import DetectionResult


def _starts(length: int, side: int, step: int) -> Iterator[int]:
    """Anchor the last window at the edge, including the case of one short window."""
    last = max(0, length - side)
    yield from range(0, last, step)
    yield last


def windows(
    image: ImageLike, tile_size: int, overlap: float, iou_threshold: float
) -> Iterator[tuple[int, int, ImageLike]]:
    """Yield (left, top, tile) views in the source memory, decoding file inputs only once."""
    if is_batch(image):
        msg = "detect_tiled takes a single image"
        raise InputError(msg)
    if isinstance(tile_size, bool) or not isinstance(tile_size, numbers.Integral) or tile_size <= 0:
        msg = "tile_size must be a positive integer"
        raise InputError(msg)
    for name, value in (("overlap", overlap), ("iou_threshold", iou_threshold)):
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            msg = f"{name} must be a fraction from 0 to 1"
            raise InputError(msg)
    if overlap == 1:
        msg = "overlap must be less than 1"
        raise InputError(msg)
    side = int(tile_size)
    step = side - int(side * overlap)
    host = not arrays.is_tensor(image)
    source = _as_tensor(image, host=host)[0]
    h, w = source.shape[-2:]
    for top in _starts(h, side, step):
        for left in _starts(w, side, step):
            crop = source[:, top : top + side, left : left + side]
            yield left, top, crop.transpose(1, 2, 0) if host else crop


def merge(parts: list[tuple[int, int, DetectionResult]], iou: float) -> DetectionResult:
    """Map all boxes to the full image and suppress duplicate detections of the same class."""
    first = parts[0][2]
    if len(parts) == 1:
        return first
    boxes = arrays.cat([r.boxes for _, _, r in parts])
    scores = arrays.cat([r.scores for _, _, r in parts])
    labels = arrays.cat([r.labels for _, _, r in parts])
    shifts = [(x, y, x, y) for x, y, _ in parts]
    counts = [len(r) for _, _, r in parts]
    offsets = np.repeat(np.asarray(shifts, dtype=np.float32), counts, axis=0)
    if arrays.is_array(boxes):
        from fastforks.detection._nms_host import batched_nms  # noqa: PLC0415 - array backend

        boxes += offsets
        keep = batched_nms(boxes, scores, labels, iou)
    else:
        from fastforks._core.upload import to_device  # noqa: PLC0415 - torch backend
        from fastforks.detection._ops import cuda_nms, ops  # noqa: PLC0415 - torch backend

        boxes += to_device(arrays.to_torch(offsets), boxes.device)
        if boxes.is_cuda and len(first.class_names) == 1:
            keep = cuda_nms(boxes, scores, iou)
        else:
            keep = ops().batched_nms(boxes, scores, labels, iou)
    return replace(first, boxes=boxes[keep], scores=scores[keep], labels=labels[keep])
