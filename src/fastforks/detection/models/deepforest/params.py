"""DeepForest's parameters and constants (torch-free)."""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["ANCHOR_SIZES", "ASPECT_RATIOS", "BOX_CLIP", "DIVISIBLE", "Arch", "Params", "resize_scale"]

ANCHOR_SIZES = tuple(
    (x, int(x * 2 ** (1.0 / 3)), int(x * 2 ** (2.0 / 3))) for x in (32, 64, 128, 256, 512)
)  # fixed: torchvision RetinaNet default anchors, one tuple per level P3..P7
ASPECT_RATIOS = (0.5, 1.0, 2.0)  # fixed: torchvision RetinaNet default (height / width)
BOX_CLIP = math.log(1000.0 / 16)  # fixed: torchvision BoxCoder `bbox_xform_clip` (largest log-scale of a delta)
DIVISIBLE = 32  # fixed: torchvision GeneralizedRCNNTransform `size_divisible`


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    num_classes: int  # classes of the heads (the background is not a class)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    min_size: int  # shortest edge after resizing
    max_size: int  # longest edge cap
    topk_candidates: int  # candidates per level before NMS
    nms_iou: float  # per-class NMS IoU
    tile_size: int  # `detect_tiled`: window side in pixels
    tile_overlap: float  # `detect_tiled`: fraction adjacent windows share
    tile_iou: float  # `detect_tiled`: NMS IoU over all windows
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image


def resize_scale(h: int, w: int, p: Params) -> float:
    """Torchvision `_resize_image_and_masks`: the scale factor of an `h x w` image (shortest edge, longest-edge cap)."""
    return min(p.min_size / min(h, w), p.max_size / max(h, w))
