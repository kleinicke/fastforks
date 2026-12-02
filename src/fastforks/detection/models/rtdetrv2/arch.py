"""RT-DETRv2 parameters (card `[params]`, variant `params`, `[options]`): no PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Arch", "Params"]


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]` + variant `params`)."""

    blocks: list[int]  # ResNet blocks per stage
    bottleneck: bool  # bottleneck blocks (50, 101) or basic blocks (18, 34)
    enc_dim: int  # hybrid encoder width
    enc_ffn: int  # AIFI feed-forward width
    expansion: float  # CSP layers' hidden width / output width
    dec_layers: int  # decoder layers in the checkpoint
    eval_layers: int  # decoder layers run at inference (`eval_idx` + 1)
    num_queries: int
    num_classes: int


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    size: int  # square network input
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: kernels replays the network from a CUDA graph
