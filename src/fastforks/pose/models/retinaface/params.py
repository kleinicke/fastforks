"""RetinaFace's constants and parameters (no torch: the MLX runner and the torch network both import them)."""

from __future__ import annotations

from dataclasses import dataclass

MEAN_BGR = (104.0, 117.0, 123.0)  # fixed: reference input mean (BGR)
STEPS = (8, 16, 32)  # fixed: reference feature strides
MIN_SIZES = ((16, 32), (64, 128), (256, 512))  # fixed: reference anchor sides per level
VARIANCE = (0.1, 0.2)  # fixed: reference box coding variances (centre, size)
LANDMARKS = 5  # fixed: reference landmarks per face
LEAKY = 0.1  # fixed: reference slope of the MobileNet backbone and of FPN / SSH when out_channels <= 64
ANCHORS = 2  # fixed: reference anchors per cell (min_sizes per level)
HEAD = ANCHORS * (2 + 4 + 10)  # merged head channels: class, box, 5 landmarks
RESNET_BLOCKS = (3, 4, 6, 3)  # fixed: torchvision ResNet-50
MOBILENET = (  # fixed: reference MobileNetV1 x 0.25 (stage, out channels, stride) after the stem conv (8, stride 2)
    (1, 16, 1), (1, 32, 2), (1, 32, 1), (1, 64, 2), (1, 64, 1),
    (2, 128, 2), (2, 128, 1), (2, 128, 1), (2, 128, 1), (2, 128, 1), (2, 128, 1),
    (3, 256, 2), (3, 256, 1),
)  # fmt: skip


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    backbone: str  # "resnet50" or "mobilenet0.25"
    out_channels: int  # FPN / SSH / head width


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    nms_iou: float  # NMS IoU threshold
    score_threshold: float  # option: minimum face probability
    cuda_graphs: bool  # option: kernels replays the network from CUDA graphs for small repeated shapes
