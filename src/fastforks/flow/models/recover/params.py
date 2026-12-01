"""ReCoVEr's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    arch: Literal["rn", "mn", "cx"]  # context encoder: ResNet34, MobileNetV3-Large, ConvNeXt-T stages
    iters: int  # flow updates after the initial regression (upstream `iters`, 4)
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
