"""FILM's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` + `[options]`."""

    pyramid_levels: int  # image pyramid depth
    fusion_levels: int  # finest levels warped and fused
    specialized_levels: int  # decoder levels with their own widths
    sub_levels: int  # depth of the cascaded feature extractor's sub-trees
    filters: int  # feature width of the finest level
    flow_convs: tuple[int, ...]  # 3 x 3 convs of the flow predictors, finest first
    flow_filters: tuple[int, ...]  # their widths
    middle_only: bool  # other times by middle frames of middle frames (`InterpolationModel`)
    cuda_graphs: bool  # kernels: replay the network from a CUDA graph
