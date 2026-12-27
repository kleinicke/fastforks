"""EMA-VFI's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    width: int  # config.init_model_config F
    depths: tuple[int, ...]
    window: int  # attention window of both transformer stages
    middle_only: bool  # other times by middle frames of middle frames (`InterpolationModel`)
    tta: bool  # average with the pair rotated by 180 degrees (upstream fast_TTA)
    cuda_graphs: bool  # kernels: replay the network from a CUDA graph
    flow_scale: float  # size of the flow estimation, relative to the frames
