"""UVDoc runners: tanguymagne/UVDoc's network and its demo call (`demo.py unwarp_img`).

The photo is resized to the network size with OpenCV's `INTER_LINEAR` (float32: PyTorch's bilinear resize without
antialiasing, half-pixel centres); the predicted coarse grid of source positions in `[-1, 1]` is upsampled to the
photo's size (bilinear, corners aligned) and the full-resolution photo is resampled through it (`grid_sample`,
corners aligned), as `utils.bilinear_unwarping`. The 3-D grid head runs too (upstream's forward) and is unused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.patch import override
from fastforks._core.sampling import grid_sample
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cnn_kernels import ACT, bn_affine, conv_ep, prepare_generic
from fastforks.shared.cuda_graphs import SmallShapeGraphs

from .net import UVDocnet
from .net.model import ResidualBlockWithDilation
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.restoration._runner import Context


def unwarp(
    net: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
    image: torch.Tensor,
    size: tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """`[B, 3, H, W]` float32 in `[0, 1]` -> the unwarped `[B, 3, H, W]` float32 (`net(x)[0]`: the 2-D grid)."""
    x = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
    if dtype == torch.float16 and x.is_cuda:
        x = x.contiguous(memory_format=torch.channels_last)
    points = net(x.to(dtype))[0]
    grid = F.interpolate(points.float(), size=image.shape[-2:], mode="bilinear", align_corners=True)
    return grid_sample(image, grid.permute(0, 2, 3, 1), align_corners=True)


def _skeleton(p: Params) -> UVDocnet:
    """The network of `p` without weights."""
    return UVDocnet(num_filter=p.num_filter, kernel_size=p.kernel_size)


def _network(ctx: Context) -> UVDocnet:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(key=ctx.params.key), f"{ctx.variant.ref} checkpoint")
    return net.eval()


class Portable(Runner):
    """Plain PyTorch in the card's dtype; resizing and resampling in float32."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the checkpoint's `model_state`."""
        super().__init__(ctx)
        self.net = _network(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net.eval().to(ctx.device, self.dtype)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The unwarped batch."""
        return {"image": unwarp(self.net, image.float(), tuple(self.ctx.params.size), self.dtype)}

    def module(self) -> torch.nn.Module:
        """The network with its resize and resampling: `[B, 3, H, W]` in `[0, 1]` -> `[B, 3, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["image"])


# kernels replays a CUDA graph of the network up to this many images x H x W at the network size (launch bound:
# ~190 kernels, 488 x 712 fp16 on an RTX 5060 Ti: 1.7 ms of GPU time behind 4.8 ms of launches)
GRAPH_PIXELS = 4 * 712 * 488  # fixed: a speed threshold, not the architecture


class Kernels(Portable):
    """Channels-last fp16 convs with fused conv-BN(-residual)-ReLU epilogues, the network from a CUDA graph.

    `shared.cnn_kernels` epilogues; the unused 3-D grid head is skipped. The convs' fp16-accumulate plans are timed on
    their first call (`tune`: the dilated 5x5 convs' first plans were up to 6x slower; first call +0.09 s). 512 x 512,
    RTX 5060 Ti: 4.17 -> 1.31 ms with the measured graph (torch.compile 1.98 ms).
    """

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the network for the CUDA convolution kernels."""
        super().__init__(ctx)
        self.net.float()
        for m in self.net.modules():
            if isinstance(m, ResidualBlockWithDilation):  # the BN affines while fp32 (`bn_affine` folds the conv bias)
                m._affines = (*bn_affine(m.bn1, _conv(m.conv1)), *bn_affine(m.bn2, _conv(m.conv2)))  # noqa: SLF001  # ty: ignore[invalid-assignment]
                override(m, _residual_block)
        prepare_generic(self.net, ctx.device, tune=True)
        self.dtype = torch.float16
        self.graphs = SmallShapeGraphs(self._points, pixels=GRAPH_PIXELS, enabled=ctx.params.cuda_graphs)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The unwarped batch."""
        return {"image": unwarp(self._network, image.float(), tuple(self.ctx.params.size), self.dtype)}

    def release_graphs(self) -> None:
        """Release the CUDA graphs and their pool."""
        self.graphs.release()

    def _network(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.graphs(x),)

    def _points(self, x: torch.Tensor) -> torch.Tensor:
        """`UVDocnet.forward`'s 2-D grid (the 3-D head is unused)."""
        n = self.net
        y = n.resnet_down(n.resnet_head(x))
        bridges = [n.bridge_1, n.bridge_2, n.bridge_3, n.bridge_4, n.bridge_5, n.bridge_6]
        return n.out_point_positions2D(n.bridge_concat(torch.cat([b(y) for b in bridges], dim=1)))


def _conv(m: torch.nn.Module) -> torch.nn.Conv2d:
    """The conv of `conv3x3` (a Conv2d) or `dilated_conv` (a Sequential of one Conv2d)."""
    return m[0] if isinstance(m, torch.nn.Sequential) else m  # ty: ignore[invalid-return-type]


def _residual_block(self: ResidualBlockWithDilation, x: torch.Tensor) -> torch.Tensor:
    """`ResidualBlockWithDilation.forward` with BN, the residual add and ReLU in the conv epilogues."""
    s1, t1, s2, t2 = self._affines  # ty: ignore[not-iterable]
    residual = x if self.downsample is None else self.downsample(x)
    out = conv_ep(_conv(self.conv1), x, s1, t1, ACT["relu"])
    return conv_ep(_conv(self.conv2), out, s2, t2, ACT["relu"], r=residual)


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
