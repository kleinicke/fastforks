"""BridgeDepth options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture (card `[params]`)."""

    encoder: str  # DINOv2 encoder of the Depth Anything V2 branch
    backbone: str  # stereo feature encoder: "resnet" (upstream BasicEncoder-style) or "convnext" (ConvNeXt-T + DPT)
    backbone_channels: int
    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
