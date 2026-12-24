"""MemFlow runners: weights -> network and the forward pass of a pair."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import GELU
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, raft_flow
from fastforks.kernels.cudnn_hacc import first_channels, module_conv, pad8
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunablePairGraph
from fastforks.shared.instance_norm import fuse_unimatch_encoder

from .net import LEVELS, MemFlowNet, MotionEncoder, PCBlock, ResidualBlock, convert
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.kernels import CubinModule
    from fastforks.flow._runner import Context


def _net(ctx: Context) -> MemFlowNet:
    net = MemFlowNet(ctx.params.train_avg_length)
    sd = convert(ctx.state_dict(key="model"))
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net.eval().to(ctx.device)


class Portable(TunablePairGraph, Runner):
    """Plain PyTorch; on CUDA in fp16 the encoders and the update block run under autocast, the correlation in fp32."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        self.net.corr = ctx.params.corr
        self.fp16 = ctx.dtype == "float16"

    def _flow(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        return self.net.forward_pair(image1, image2, self.ctx.params.iters, fp16=self.fp16)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self._flow(image1, image2)}

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        iters, fp16 = self.ctx.params.iters, self.fp16
        return Forward(self.net, lambda net, image1, image2: net.forward_pair(image1, image2, iters, fp16=fp16))


def _kernel_lookup(k: CubinModule, f1: torch.Tensor, f2: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The 4-level 9 x 9 windows of the correlation computed on the fly by `raft_flow`: O(HW) memory, no volume.

    Upstream's pyramid average-pools the all-pairs volume over fmap2's pixels, which commutes with the dot product,
    so only the pooled fmap2 pyramid is kept (fp16). Operands are the fp16 features with fp32 sums and bilinear
    weights; the windows are written in fp16, which the update block casts them to.
    """
    b, c, h, w = f1.shape

    a = f1.to(torch.float16).permute(0, 2, 3, 1).contiguous()
    pyr = [x.permute(0, 2, 3, 1) for x in raft_flow.feature_pyramid(f2, LEVELS)]
    side = LEVELS * 81
    wide = side + -side % 8  # with zero channels, as the convs read them
    scale = 1 / math.sqrt(c)

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        xy = coords.permute(0, 2, 3, 1).contiguous()
        out = torch.empty(b, h, w, wide, dtype=torch.float16, device=coords.device)
        out[..., side:] = 0
        for i in range(b):
            raft_flow.corr_lookup(k, "corr_tile_c256_r4", a[i], [p[i] for p in pyr], h, w, xy[i], out[i], wide, scale)
        return first_channels(out.permute(0, 3, 1, 2), side)

    return lookup


# fixed: float16 readout softmax matrix rows kept across the iterations (the rest are fused attention in each one)
ATTENTION_MATRIX_BYTES = 1 << 30


def _prepare_depthwise(conv: torch.nn.Conv2d) -> None:
    """The `[k, k, C]` taps of a depthwise conv for `_depthwise`, C padded to a multiple of 8.

    With the residual (centre + 1): `gelu(x + conv(x))` is one pass over the map, its sums in fp32.
    """
    k, pad = conv.kernel_size[0], -conv.in_channels % 8
    taps = conv.weight.detach().float()
    taps[:, :, k // 2, k // 2] += 1
    conv.register_buffer("taps", conv_ops.rsc(F.pad(taps, (0, 0) * 3 + (0, pad)).half()))
    conv.bias = torch.nn.Parameter(F.pad(cast("torch.Tensor", conv.bias).detach().half(), (0, pad)))
    del conv.weight


def _depthwise(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`gelu(x + conv(x))`."""
    k, c = conv.kernel_size[0], x.shape[1]
    x, taps, bias = pad8(x), conv.get_buffer("taps"), conv.bias
    return first_channels(conv_ops.dwconv(x, taps, bias, (1, 1), (k // 2, k // 2), GELU), c)


def _pcblock(m: PCBlock, x: torch.Tensor, act: int = 0) -> torch.Tensor:
    """`act(PCBlock.forward)`, each sum and GELU in the pass of the conv before it (channels-last fp16)."""
    conv1, conv2, conv3, conv4 = (cast("torch.nn.Conv2d", c) for c in (m.ffn1[0], m.ffn1[2], m.ffn2[0], m.ffn2[2]))
    x = module_conv(conv2, module_conv(conv1, x, act=GELU), res=x, act=GELU)
    for conv in m.conv_list:
        x = _depthwise(cast("torch.nn.Conv2d", conv), x)
    x = module_conv(m.pw, x, res=x, act=GELU)
    return module_conv(conv4, module_conv(conv3, x, act=GELU), act=act)


def _motion(enc: MotionEncoder, flow: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """`MotionEncoder.forward` in fp16."""
    cor = _pcblock(enc.convc2, _pcblock(enc.convc1, corr, GELU))
    y = _pcblock(enc.conv, torch.cat([cor, _pcblock(enc.convf2, module_conv(enc.convf1, flow))], 1))
    out = pad8(y)  # the flow takes the place of the zero channels
    out[:, y.shape[1] :] = flow
    return out


class Kernels(Portable):
    """The portable fp16 pass on the fused convs, the correlation windows computed on the fly (`raft_flow`).

    No all-pairs volume; the maps are channels-last, each residual and activation in the pass of the conv before it.
    """

    _GRAPH_PIXELS = 384 * 640  # fixed: graph work limit (batch x padded image pixels)

    def __init__(self, ctx: Context) -> None:
        """Build the network and bind the lookup kernel."""
        super().__init__(ctx)

        self.lookup = functools.partial(_kernel_lookup, raft_flow.load(ctx.device))
        cudnn_hacc.load(ctx.device)
        net = self.net
        fold_batchnorms(net.cnet)
        cudnn_hacc.join_act(net.cnet, act="relu1")
        for m in net.cnet.modules():
            if isinstance(m, ResidualBlock):
                override(m, cudnn_hacc.raft_block)
        fuse_unimatch_encoder(net.fnet)
        for m in net.modules():
            if isinstance(m, PCBlock):
                for conv in m.conv_list:
                    _prepare_depthwise(cast("torch.nn.Conv2d", conv))
                override(m, _pcblock)
        half_weights(net)
        net.update_block.aggregator.half()
        override(net.update_block.encoder, _motion)
        cudnn_hacc.route_convs(net.modules(), exact=True)
        self._graphs = SmallShapeGraphs(
            self._eager,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs,
            capture_after=2,
            one_shape=True,
            capture_warmup=False,
        )

    def _eager(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        iters = self.ctx.params.iters
        return self.net.forward_pair(
            image1, image2, iters, corr_fn=self.lookup, fp16=True, matrix_bytes=ATTENTION_MATRIX_BYTES
        )

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Use the kernels runner's own capture policy."""
        return {"flow": self._graphs(image1, image2)}

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        self._graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: the lookup is a kernel launch."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_flow",), cache_mb=1024)}
