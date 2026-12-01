"""RTMDet's parameters and constants (torch-free: the NumPy runner reads them without importing the network)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MEAN", "PAD", "STD", "STRIDES", "Arch", "Params", "fit"]

MEAN = (123.675, 116.28, 103.53)  # fixed: reference data_preprocessor mean (RGB, 0..255)
STD = (58.395, 57.12, 57.375)  # fixed: reference data_preprocessor std (RGB, 0..255)
PAD = 114.0  # fixed: reference test pipeline `Pad(pad_val=dict(img=(114, 114, 114)))`
STRIDES = (8, 16, 32)  # fixed: architecture (the three head levels)


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    deepen: float  # CSPNeXt depth factor (blocks per stage)
    widen: float  # width factor (channels of backbone, neck and head)
    neck_blocks: int  # blocks per neck `CSPLayer`
    num_classes: int  # class logits per cell
    exp_on_reg: bool  # distances are exp(output) (M / L / X) rather than the output
    depthwise: bool  # depthwise-separable 3 x 3 convs (nano)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    size: int  # square network input (the image is fitted into it)
    nms_pre: int  # candidates per level that enter NMS
    nms_iou: float  # NMS IoU threshold
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: kernels replays the network from a CUDA graph


def fit(h: int, w: int, size: int) -> tuple[int, int]:
    """The resized `(height, width)` of an `h x w` image (mmcv `rescale_size`; at least one pixel per side)."""
    s = size / max(h, w)
    return max(int(h * s + 0.5), 1), max(int(w * s + 0.5), 1)
