"""DETR's parameters and constants (torch-free: the NumPy runner reads them without importing the network)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LN_EPS", "MEAN", "POS_TEMPERATURE", "STD", "UNUSED_IDS", "Arch", "Params", "class_ids", "resized_size"]

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: ImageNet statistics of the DETR input transform
POS_TEMPERATURE = 10000.0  # fixed: DETR `PositionEmbeddingSine`
LN_EPS = 1e-5  # fixed: `nn.LayerNorm` default
UNUSED_IDS = (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)  # fixed: COCO category ids without a class (1..90)


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]`)."""

    blocks: list[int]  # bottleneck blocks per ResNet stage
    d_model: int
    heads: int
    enc_layers: int
    dec_layers: int
    ffn: int
    num_queries: int
    num_classes: int  # class ids incl. the unused ones (91); the head has one more output (no object)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    min_size: int  # shortest edge after resizing
    max_size: int  # longest edge cap
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: kernels replays the network from a CUDA graph for repeated shapes


def class_ids(num_ids: int) -> np.ndarray:
    """COCO category id (index) -> `coco-80` label, -1 for the unused ids and the padding id 0 (and ids above 90)."""
    out, nxt = np.full(num_ids, -1, np.int64), 0
    for i in range(1, min(num_ids, 91)):
        if i not in UNUSED_IDS:
            out[i], nxt = nxt, nxt + 1
    return out


def resized_size(h: int, w: int, short: int, long: int) -> tuple[int, int]:
    """DETR `RandomResize.get_size_with_aspect_ratio` (truncating, not rounding)."""
    size = short
    if max(h, w) / min(h, w) * size > long:
        size = round(long * min(h, w) / max(h, w))
    if min(h, w) == size:
        return h, w
    if w < h:
        return int(size * h / w), size
    return size, int(size * w / h)
