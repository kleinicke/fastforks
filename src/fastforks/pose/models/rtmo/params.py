"""RTMO's constants and parameters (torch-free: the MLX runners and the networks import them)."""

from __future__ import annotations

from dataclasses import dataclass

STAGES = ((64, 128, 3), (128, 256, 9), (256, 512, 9), (512, 1024, 3))  # fixed: CSPDarknet P5 (in, out, blocks)
SPP_KERNELS = (5, 9, 13)  # fixed: reference SPP max-pool sizes
HIDDEN = 256  # fixed: reference neck width (all variants)
HEADS = 8  # fixed: reference encoder attention heads
FFN = 1024  # fixed: reference encoder feed-forward width
TEMPERATURE = 10000.0  # fixed: reference sine position temperature of the encoder
REP_BLOCKS = 3  # fixed: reference CSPRep blocks before the depth factor
POSE_VEC = 512  # fixed: reference pose vector / projector width before the width factor
POSE_CONV = 36  # fixed: reference pose branch channels per group before the width factor
POSE_GROUPS = 8  # fixed: reference pose branch groups
STRIDES = (16, 32)  # fixed: the two maps the head reads
KPT_FEAT = 128  # fixed: reference DCC feature channels per keypoint
GAU_EXPAND = 256  # fixed: reference GAU expanded width (u, v)
BINS = (192, 256)  # fixed: reference DCC bins along x, y
BN_EPS_YOLOX = 1e-3  # fixed: reference BatchNorm eps of the backbone and the head convs
BN_EPS = 1e-5  # fixed: reference BatchNorm eps elsewhere (PyTorch default)
NORM_EPS = 1e-5  # fixed: reference ScaleNorm eps
SOFTMAX_EPS = 1e-8  # fixed: reference eps in the bin normalisation
LOGIT_CLAMP = 5e4  # fixed: reference clamp of the bin logits

PAD = 114.0  # fixed: reference letterbox fill (BottomupResize pad_val)
PADDING = 1.25  # fixed: reference box padding for the DCC bins (bbox_padding)
WARP_BITS = 5  # fixed: OpenCV INTER_BITS (bilinear source coordinates in 1/32 px)
AB_BITS = 10  # fixed: OpenCV AB_BITS (warpAffine fixed point before the 1/32 rounding)
IOU_EPS = 1e-6  # fixed: reference lower bound of the union in the NMS IoU


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    deepen: float  # depth factor (blocks per stage)
    widen: float  # width factor (channels)
    keypoints: int  # keypoints per person (17 COCO keypoints)
    size: int  # network input side (square letterbox)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    nms_iou: float  # NMS IoU threshold
    score_threshold: float  # option: minimum person score
    cuda_graphs: bool = True
