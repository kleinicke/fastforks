"""YuNet's constants and parameters (no torch: the MLX runner and the torch network both import them)."""

from __future__ import annotations

from dataclasses import dataclass

STRIDES = (8, 16, 32)  # fixed: reference feature strides
DIVISOR = 32  # fixed: reference evaluation padding (`Pad(size_divisor=32)`)
LANDMARKS = 5  # fixed: reference landmarks per face
LEVELS = 3  # fixed: reference stride 8 / 16 / 32 maps
HEAD = 1 + 1 + 4 + 10  # merged head channels: class, objectness, box, 5 landmarks
PARTS = ("cls", "obj", "bbox", "kps")  # checkpoint head names in merged channel order


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`: the two released sizes differ in two places."""

    stage1: int  # channels out of `model1` (yunet_n 64, yunet_s 32)
    shared_convs: int  # shared head units per level (yunet_n 1, yunet_s 0)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    nms_iou: float  # NMS IoU threshold
    score_threshold: float  # option: minimum face score
    cuda_graphs: bool  # option: kernels replays the network from CUDA graphs for small repeated shapes
