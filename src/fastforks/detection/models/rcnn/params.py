"""R-CNN's parameters and constants (torch-free: the NumPy runner reads them without importing the network)."""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "BOX_WEIGHTS",
    "CANONICAL_LEVEL",
    "CANONICAL_SIZE",
    "MASK_THRESHOLD",
    "PASTE_LIMIT",
    "PIXEL_MEAN_BGR",
    "RPN_WEIGHTS",
    "SCALE_CLAMP",
    "Arch",
    "Params",
    "resized_size",
]

PIXEL_MEAN_BGR = (103.530, 116.280, 123.675)  # fixed: detectron2 MODEL.PIXEL_MEAN (BGR, 0..255; PIXEL_STD is 1)
RPN_WEIGHTS = (1.0, 1.0, 1.0, 1.0)  # fixed: detectron2 MODEL.RPN.BBOX_REG_WEIGHTS
BOX_WEIGHTS = (10.0, 10.0, 5.0, 5.0)  # fixed: detectron2 MODEL.ROI_BOX_HEAD.BBOX_REG_WEIGHTS
SCALE_CLAMP = math.log(1000.0 / 16)  # fixed: detectron2 _DEFAULT_SCALE_CLAMP (largest log-scale of a box delta)
CANONICAL_LEVEL, CANONICAL_SIZE = 4, 224  # fixed: detectron2 ROIPooler (box of side 224 -> level 4)
MASK_THRESHOLD = 0.5  # fixed: detectron2 detector_postprocess
PASTE_LIMIT = 1024**3  # fixed: detectron2 GPU_MEM_LIMIT, bytes of float32 masks pasted at once on a GPU


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]`)."""

    blocks: list[int]  # bottleneck blocks per stage res2..res5
    fpn_dim: int  # FPN / RPN width
    num_anchors: int  # anchors per location (aspect ratios)
    box_pool: int  # box ROIAlign output side
    mask_pool: int  # mask ROIAlign output side
    fc_dim: int  # box head FC width
    num_classes: int
    mask: bool  # whether the variant has a mask head


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    min_size: int  # shortest edge after resizing
    max_size: int  # longest edge cap
    size_divisibility: int  # padding multiple
    anchor_sizes: list[int]  # anchor side per level P2..P6
    aspect_ratios: list[float]  # anchor height / width
    pre_nms_topk: int  # RPN proposals per level before NMS
    post_nms_topk: int  # RPN proposals after NMS
    rpn_nms: float  # RPN NMS IoU
    box_nms: float  # per-class NMS IoU of the detections
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image


def resized_size(h: int, w: int, short: int, long: int) -> tuple[int, int]:
    """detectron2 `ResizeShortestEdge.get_output_shape`."""
    scale = short / min(h, w)
    nh, nw = (float(short), scale * w) if h < w else (scale * h, float(short))
    if max(nh, nw) > long:
        s = long / max(nh, nw)
        nh, nw = nh * s, nw * s
    return int(nh + 0.5), int(nw + 0.5)
