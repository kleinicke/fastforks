"""HITNet options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Architecture of a variant (card `[params]`, identical to the numbers inside the authors' graph)."""

    in_ch: int
    channels: list[int]
    disparities: list[int]
    refine_channels: list[int]
    refine_dilations: list[list[int]]
    refine_sad_scale: list[float]
    pad_multiple: int
    pad_value: float
    pad_value_right: float
    conv_acc32: bool  # kernels: the fused convolutions accumulate in fp32 (fp16 sums drift on the deep Middlebury net)
    cuda_graphs: bool  # option: kernels replays CUDA graphs for small repeated shapes

    def refine(self) -> list:
        """The refinement stages (`refine_sad_scale` 0: no warp SAD)."""
        from .net.hitnet import Refine  # noqa: PLC0415 - torch

        return [
            Refine(c, tuple(d), s or None)
            for c, d, s in zip(self.refine_channels, self.refine_dilations, self.refine_sad_scale, strict=True)
        ]
