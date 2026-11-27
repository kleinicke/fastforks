"""UVDoc runners: tanguymagne/UVDoc's network and its demo call (`demo.py unwarp_img`).

The photo is resized to the network size with OpenCV's `INTER_LINEAR` (float32: PyTorch's bilinear resize without
antialiasing, half-pixel centres); the predicted coarse grid of source positions in `[-1, 1]` is upsampled to the
photo's size (bilinear, corners aligned) and the full-resolution photo is resampled through it (`grid_sample`,
corners aligned), as `utils.bilinear_unwarping`. The 3-D grid head runs too (upstream's forward) and is unused.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared.cnn_kernels import prepare_generic

from .net import UVDocnet

if TYPE_CHECKING:
    from fastforks.restoration._runner import Context


@dataclass(frozen=True)
class Params:
    """Card `[params]`."""

    scale: int  # 1
    num_filter: int  # 32
    kernel_size: int  # 5
    size: tuple[int, int]  # network input (height, width)
    key: str  # checkpoint key ("model_state")


def unwarp(net: torch.nn.Module, image: torch.Tensor, size: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
    """`[B, 3, H, W]` float32 in `[0, 1]` -> the unwarped `[B, 3, H, W]` float32."""
    x = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
    if dtype == torch.float16 and x.is_cuda:
        x = x.contiguous(memory_format=torch.channels_last)
    points, _ = net(x.to(dtype))
    grid = F.interpolate(points.float(), size=image.shape[-2:], mode="bilinear", align_corners=True)
    return F.grid_sample(image, grid.permute(0, 2, 3, 1), align_corners=True)


class Portable(Runner):
    """Plain PyTorch in the card's dtype; resizing and resampling in float32."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the checkpoint's `model_state`."""
        super().__init__(ctx)
        p = ctx.params
        self.net = UVDocnet(num_filter=p.num_filter, kernel_size=p.kernel_size)
        load_strict(self.net, ctx.state_dict(key=p.key), f"{ctx.variant.ref} checkpoint")
        self.dtype = getattr(torch, ctx.dtype)
        self.net.eval().to(ctx.device, self.dtype)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The unwarped batch."""
        return {"image": unwarp(self.net, image.float(), tuple(self.ctx.params.size), self.dtype)}

    def module(self) -> torch.nn.Module:
        """The network with its resize and resampling: `[B, 3, H, W]` in `[0, 1]` -> `[B, 3, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["image"])


class Kernels(Portable):
    """Channels-last fp16 convolutions with fused conv-BN-ReLU epilogues (`shared.cnn_kernels`)."""

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the network for the CUDA convolution kernels."""
        super().__init__(ctx)
        self.net.float()
        prepare_generic(self.net, ctx.device)
        self.dtype = torch.float16


RUNNERS = {"portable": Portable, "kernels": Kernels}
