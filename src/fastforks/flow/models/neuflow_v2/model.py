"""NeuFlow v2 runners: weights -> network, the portable forward pass and the kernels one (no correlation volume)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.kernels import half_rate_fp32_acc
from fastforks._core.patch import is_base, override
from fastforks.flow._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunablePairGraph

from .net import ConvBlock, NeuFlow
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from fastforks._core.kernels import CubinModule
    from fastforks.flow._runner import Context


class Portable(TunablePairGraph, Runner):
    """Plain PyTorch; in fp16 the convolutions and the cross-attention run under autocast, the volume is fp16."""

    dtypes = ("float32", "float16")
    Params = Params
    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti, Windows,
    # fp16, 8 pairs 480 x 640: 22.1 -> 7.9 ms per pair), not at 720p (30.2 vs 29.7 ms, and 4 GB for 8 pairs)
    batch_pixels = 1_300_000

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = NeuFlow()
        sd = ctx.state_dict(key="model")
        check_fits(self.net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
        self.net.load_state_dict(sd)
        self.net.fp16 = ctx.dtype == "float16"
        self.net.eval().to(ctx.device)
        if ctx.device.type == "cuda" and self.net.fp16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (1080p portable 84.8 -> 82.1 ms, kernels 71.7 -> 68.8 ms and 652 -> 517 MB; RTX 5060 Ti, Windows)
            # Refinement reuses the same filters at every step. Keep autocast's GEMM operands
            # in half between calls, leaving normalization and the flow updates in float32.
            half_weights(self.net)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self.net(image1, image2, self.ctx.params.iters)}

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        iters = self.ctx.params.iters
        return Forward(self.net, lambda net, image1, image2: net(image1, image2, iters))


def _kernel_lookup(k: CubinModule, features: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The 9 x 9 window of the correlation computed on the fly by `raft_flow`'s lookup: O(HW) memory, no volume.

    On supported builds 8 x 4 pixels share a tensor-core GEMM over their window (one warp per pixel
    where the windows spread); measured: Orin, 1080x1920 pair, 378 ms with the warp-per-pixel lookup vs 317 ms.

    Same operands as the portable path (the fp16 features), fp32 sums and bilinear weights; the window is written in
    fp16, which the refinement convolutions cast it to anyway.
    """
    from fastforks.kernels.raft_flow import single_level_lookup  # noqa: PLC0415 - kernels only

    return single_level_lookup(k, *features.chunk(2, dim=0))


def _norm_act(block: ConvBlock, norm: torch.nn.BatchNorm2d, x: torch.Tensor) -> torch.Tensor:
    from fastforks.kernels import flow_upsample  # noqa: PLC0415 - kernels only

    if (y := flow_upsample.bn_leaky_(x, norm, block.relu.negative_slope)) is not None:
        return y
    return block.relu(norm(x))  # older builds, other layouts


def _conv_block(block: ConvBlock, x: torch.Tensor) -> torch.Tensor:
    """Upstream `ConvBlock.forward` with each BatchNorm and LeakyReLU as one in-place pass (`flow_upsample.bn_leaky_`).

    Orin 1080p: cuDNN's channels-last inference batch norm and torch's activation are two passes over the backbone's
    largest maps.
    """
    x = _norm_act(block, block.norm1, block.conv1(x))
    return _norm_act(block, block.norm2, block.conv2(x))


def _use_hacc(net: torch.nn.Module) -> int:
    """Run the 8-aligned dense convs on `cudnn_hacc` (fp16 accumulation); returns how many.

    GeForce only (fp32 accumulation at half rate there): RTX 5060 Ti 1080x1920 pair 51.0 -> 41.6 ms; 375x1242 does not
    move (launch-bound, graph replay).
    """
    from torch import nn  # noqa: PLC0415 - kernels only

    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

    n = 0
    for c in net.modules():
        if (
            is_base(c, nn.Conv2d)
            and c.groups == 1
            and c.padding_mode == "zeros"
            and not isinstance(c.padding, str)
            and c.in_channels % 8 == 0
            and c.out_channels % 8 == 0
        ):
            override(c, cudnn_hacc.module_conv if c.bias is None else cudnn_hacc.module_conv_fused_bias)
            n += 1
    return n


_GRAPH_PIXELS = 1_000_000  # fixed: batch x padded H x W; launch-bound up to 544x960, 720x1280 still gains 6 %
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Portable):
    """The portable fp16 pass with the correlation window computed on the fly (`raft_flow`): no all-pairs volume.

    A repeated input shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager
    pass is launch-bound there.
    """

    batch_pixels = _GRAPH_PIXELS  # each chunk of a batch replays a graph

    def __init__(self, ctx: Context) -> None:
        """Build the network and bind the lookup kernel."""
        super().__init__(ctx)
        from fastforks.kernels import raft_flow  # noqa: PLC0415 - needs the kernel library

        self.net.correlate = functools.partial(_kernel_lookup, raft_flow.load(ctx.device))
        if self.net.fp16 and "flow_upsample" in ctx.card.kernel_libs_on(ctx.device):
            for block in self.net.modules():
                if isinstance(block, ConvBlock):
                    override(block, _conv_block)
        libs = ctx.card.kernel_libs_on(ctx.device)
        if self.net.fp16 and "cudnn_hacc" in libs and half_rate_fp32_acc(ctx.device):
            from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

            cudnn_hacc.load(ctx.device)
            _use_hacc(self.net)
        self._graphs = SmallShapeGraphs(self._run, pixels=_GRAPH_PIXELS, graphs=_GRAPHS, enabled=ctx.params.cuda_graphs)

    def _run(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        return self.net(image1, image2, self.ctx.params.iters)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self._graphs(image1, image2)}

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: the lookup is a kernel launch."""
        return Runner.module(self)


class _OnePair(Portable):
    """Portable for the MLX graph port: one pair per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OnePair, cache_mb=512)}
