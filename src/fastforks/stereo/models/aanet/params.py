"""AANet options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture of a variant (variant `params`).

    Attributes:
        plus: AANet+ (GA-Net feature pyramid + hourglass refinement) instead of AANet (AANet feature extractor + FPN
            + StereoDRNet refinement).
        max_disp: Disparity range of the full-resolution cost volume.
    """

    plus: bool
    max_disp: int
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes
