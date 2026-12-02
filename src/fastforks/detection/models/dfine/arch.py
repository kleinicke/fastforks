"""D-FINE parameters (card `[params]`, variant `params`, `[options]`): no PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Arch", "Params"]


@dataclass(frozen=True)
class Arch:
    """Network shape (card `[params]` + variant `params`)."""

    stem: list[int]  # the two stem widths
    mid: list[int]  # per stage: width of the block layers
    out: list[int]  # per stage: output width
    blocks: list[int]  # per stage: blocks
    layers: int  # layers per block
    lab: bool  # learnable affine block after every activation
    levels: int  # feature levels used (the last ones of the backbone)
    enc_dim: int  # hybrid encoder width
    dec_dim: int  # decoder width
    enc_ffn: int  # AIFI feed-forward width
    dec_ffn: int  # decoder feed-forward width
    csp_blocks: int  # RepVGG blocks per CSP layer
    expansion: float  # width of the CSP branches relative to the encoder
    dec_layers: int
    points: list[int]  # deformable sampling points per level
    num_queries: int
    num_classes: int
    reg_scale: float  # curvature of the bin positions and the edge distance unit (checkpoint's `reg_scale`)
    act: str  # decoder feed-forward and head MLP activation: "relu" (D-FINE) or "silu" (DEIM)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    size: int  # square network input
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: kernels replays the network from a CUDA graph
