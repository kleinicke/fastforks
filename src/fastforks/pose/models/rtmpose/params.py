"""RTMPose's parameters and architecture constants, importable without torch."""

from __future__ import annotations

from dataclasses import dataclass

SPLIT = 2  # fixed: architecture (SimCC bins per input pixel, `simcc_split_ratio`)
NORM_EPS = 1e-5  # fixed: architecture (ScaleNorm clamp)
SHUFFLE = 2  # fixed: architecture (RTMW head pixel shuffle: stride 32 -> 16)


@dataclass(frozen=True)
class Arch:
    """Card `[params]` + variant `params`."""

    deepen: float  # CSPNeXt depth factor (blocks per stage)
    widen: float  # CSPNeXt width factor (channels)
    keypoints: int  # SimCC outputs (the variant's label set)
    height: int  # network input height
    width: int  # network input width
    neck: bool  # RTMW: PAFPN neck + the two-scale head
    score_scale: float  # brings the SimCC peaks to about 0..1 (0.1: trained with loss temperature 1 instead of 10)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    flip_test: bool  # average with the mirrored crop (option; the reference's COCO AP protocol)
