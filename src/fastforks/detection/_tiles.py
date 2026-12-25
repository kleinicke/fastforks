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


_EDGE = 0.01  # a box that ends within this fraction of a tile from its border is cut by it
_INSIDE = 0.5  # the part of a cut box that has to lie in the other box
_WHOLE = 0.5  # an uncut box replaces a cut one from this fraction of its score on


def _cut(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, low: np.ndarray, tile: np.ndarray) -> np.ndarray:
    """Boxes `[N]` bool that a tile border cuts and that a box of their class from another tile replaces.

    Most of the cut box lies in the other one, which has a better score, or is not cut and has at least half the score.
    `low` `[N, 2]`: left and top of the tile of each box; `tile`: width and height of the tiles. The borders of the
    image itself cut nothing.
    """
    high, far, edge = low + tile, low.max(0) + tile, _EDGE * tile
    ends = ((low > 0) & (boxes[:, :2] <= low + edge)) | ((high < far) & (boxes[:, 2:] >= high - edge))
    ends, area, out = ends.any(1), (boxes[:, 2:] - boxes[:, :2]).prod(1), np.zeros(len(boxes), dtype=bool)
    for corner in np.unique(low[ends], axis=0):
        i, away = np.flatnonzero(ends & (low == corner).all(1)), np.abs(low - corner)
        j = np.flatnonzero((away < tile).all(1) & away.any(1))  # the boxes of the tiles that overlap this one
        rows, cols = np.nonzero(labels[i, None] == labels[j])
        i, j = i[rows], j[cols]
        better = (scores[j] > scores[i]) | (~ends[j] & (scores[j] >= _WHOLE * scores[i]))
        shared = np.minimum(boxes[i, 2:], boxes[j, 2:]) - np.maximum(boxes[i, :2], boxes[j, :2])
        out[i[better & (shared.clip(0).prod(1) > _INSIDE * area[i])]] = True
    return out


def merge(
    parts: list[tuple[int, int, DetectionResult]], iou: float, tile: tuple[int, int] | None = None
) -> DetectionResult:
    """Map all boxes to the full image and suppress duplicate detections of the same class.

    `tile`: (width, height) of the tiles, to first drop the cut parts of objects that another tile shows (`_cut`).
    """
    first = parts[0][2]
    if len(parts) == 1:
        return first
    boxes = arrays.cat([r.boxes for _, _, r in parts])
    scores = arrays.cat([r.scores for _, _, r in parts])
    labels = arrays.cat([r.labels for _, _, r in parts])
    corners = np.asarray([(x, y) for x, y, _ in parts], dtype=np.float32)
    low = np.repeat(corners, [len(r) for _, _, r in parts], axis=0)
    offsets = np.tile(low, 2)
    host = arrays.is_array(boxes)
    if host:
        from fastforks.detection._nms_host import batched_nms  # noqa: PLC0415 - array backend

        boxes += offsets
    else:
        from fastforks._core.upload import to_device  # noqa: PLC0415 - torch backend
        from fastforks.detection._ops import batched_nms  # noqa: PLC0415 - torch backend

        boxes += to_device(arrays.to_torch(offsets), boxes.device)
    if tile is not None and len(low):
        cut = _cut(*map(arrays.to_numpy, (boxes, scores, labels)), low, np.asarray(tile, dtype=np.float32))
        rows = np.flatnonzero(~cut) if host else arrays.to_torch(np.flatnonzero(~cut), boxes.device)
        boxes, scores, labels = boxes[rows], scores[rows], labels[rows]
    keep = batched_nms(boxes, scores, labels, iou)  # ty: ignore[invalid-argument-type] - the one of the backend
    return replace(first, boxes=boxes[keep], scores=scores[keep], labels=labels[keep])
