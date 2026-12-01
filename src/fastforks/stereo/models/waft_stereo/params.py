"""WAFT-Stereo options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture of a variant (card `[params]` + variant `params`)."""

    max_disp: int
    arch: str  # Depth Anything V2 feature encoder: "vits" or "vitb"
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
