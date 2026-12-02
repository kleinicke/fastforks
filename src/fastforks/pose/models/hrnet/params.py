"""HRNet's network sizes and options: the torch-free part (`net.py` and `mlx.py` import them)."""

from __future__ import annotations

from dataclasses import dataclass

MODULES = (1, 4, 3)  # fixed: modules of the stages with 2, 3 and 4 branches (reference config)
STRIDE = 4  # fixed: crop pixels per heatmap pixel
REFINE = 0.25  # fixed: reference shift towards the larger neighbour, in heatmap pixels (refine_keypoints)


@dataclass(frozen=True)
class Arch:
    """Network size."""

    channels: int  # width of the 1/4 branch (branch b: channels * 2^b)
    keypoints: int
    height: int  # crop size
    width: int


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    flip_test: bool  # average with the mirrored crop (option; the reference's COCO AP protocol)
    cuda_graphs: bool  # kernels: replay a CUDA graph per person bucket (option)
