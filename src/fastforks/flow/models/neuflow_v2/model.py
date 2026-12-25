"""NeuFlow v2 runners: weights -> network, the portable forward pass and the kernels one (no correlation volume)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks._optimize.conv_ops import SLOPE
from fastforks.flow._raft import kernel_flow_lookup
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, gmflow_match
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunablePairGraph

from .net import Conv, ConvBlock, NeuFlow
from .params import Params

if TYPE_CHECKING:
    import torch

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
        fold_batchnorms(self.net.eval())
        self.net.fp16 = ctx.dtype == "float16"
        self.net.to(ctx.device)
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


def _leaky(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`leaky_relu(conv(x), 0.1)` in one pass."""
    run, pad = cudnn_hacc.load(x.device).conv, cast("tuple[int, int]", conv.padding)
    return run(x.half(), conv.weight, conv.bias, pad, conv.stride, act=SLOPE, affine=(0.1, 0.0), exact=True)


def _conv_block(block: ConvBlock, x: torch.Tensor) -> torch.Tensor:
    return _leaky(block.conv2, _leaky(block.conv1, x))


def _conv(m: Conv, x: torch.Tensor) -> torch.Tensor:
    return _leaky(m.conv, x)


_GRAPH_PIXELS = 1_000_000  # fixed: batch x padded H x W; launch-bound up to 544x960, 720x1280 still gains 6 %
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Portable):
    """The portable fp16 pass with fused convs, the matching in one pass and the lookup without the all-pairs volume.

    A repeated input shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager
    pass is launch-bound there.
    """

    batch_pixels = _GRAPH_PIXELS  # each chunk of a batch replays a graph

    def __init__(self, ctx: Context) -> None:
        """Build the network and bind the kernels."""
        super().__init__(ctx)
        self.net.correlate = lambda features: kernel_flow_lookup(*features.chunk(2, dim=0))
        self.net.attend = gmflow_match.expected_match
        if self.net.fp16:
            cudnn_hacc.route_convs(self.net.modules(), exact=True)
            for m in self.net.modules():
                if isinstance(m, (Conv, ConvBlock)):
                    override(m, _conv if isinstance(m, Conv) else _conv_block)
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
