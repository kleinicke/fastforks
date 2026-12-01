"""YOLOX's card parameters and the canvas geometry (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass

PAD = 114.0  # fixed: reference `preproc` canvas value
STRIDES = (8, 16, 32)  # fixed: architecture (the three head levels)


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    depth: float  # depth factor (bottlenecks per `CSPLayer`)
    width: float  # width factor (channels of backbone, neck and head)
    num_classes: int  # class logits per cell


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    size: int  # square network input (the image is fitted into it)
    nms_iou: float  # NMS IoU threshold
    score_threshold: float  # option: minimum score (objectness x class)
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: kernels replays the network from a CUDA graph


def fit(h: int, w: int, size: int) -> tuple[int, int]:
    """The resized `(height, width)` of an `h x w` image (reference `preproc`: truncated; at least one pixel)."""
    r = min(size / h, size / w)
    return max(int(h * r), 1), max(int(w * r), 1)
