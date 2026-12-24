"""FlowSeek runners: weights -> network and the portable forward pass."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks.flow._raft import (
    BasicBlock,
    BasicUpdateBlock,
    ConvNextBlock,
    ResNetFPN,
    fold_resnet_batchnorms,
    fuse_convnext,
)
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, dpt_fused, flow_upsample, flowseek_corr, raft_flow
from fastforks.shared import mlx_wrap
from fastforks.shared.cnn_kernels.raft import prepare_motion
from fastforks.shared.cuda_graphs import TunablePairGraph
from fastforks.shared.depth_anything_v2 import sdpa_attention, use_fast_vit

from .net import FlowSeek
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from fastforks._core.kernels import CubinModule
    from fastforks.flow._runner import Context


class Portable(TunablePairGraph, Runner):
    """Plain PyTorch; on CUDA in fp16 the networks run under autocast, motion bases and correlation in fp32.

    The card says `pad = "none"`: the network pads itself (upstream pads after Depth Anything has seen the unpadded
    images and the motion bases are made at the image size).
    """

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = FlowSeek()
        # upstream stores each shortcut batch norm twice (`bn3` and `downsample.1`, the same module); net.py has one
        sd = {k: v for k, v in ctx.state_dict().items() if ".downsample.1." not in k}
        check_fits(self.net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
        self.net.load_state_dict(sd)
        # fused attention, upstream's maths (1080x1920 kernels 146.4 -> 135.6 ms)
        sdpa_attention(self.net.dav2)
        self.net.fp16 = ctx.dtype == "float16"
        self.net.corr = ctx.params.corr
        self.net.eval().to(ctx.device)
        if ctx.device.type == "cuda" and self.net.fp16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (375x1242 85.3 -> 77.8 ms, peak 688 -> 629 MB RTX 5060 Ti, Windows); float32 stays NCHW
            if ctx.mode == "portable":
                half_weights(self.net)
            else:
                # The kernels runner needs FP32 weights until it has folded the motion encoder's BatchNorms.
                self.net.to(memory_format=torch.channels_last)
            # fp16 resize of the DPT feature to the image size: no fp32 full-resolution map and cast (1080x1920
            # 166.1 -> 161.9 ms, peak 939 -> 602 MB over resident, kernels, RTX 5060 Ti)
            self.net.half_resize = True

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a batch."""
        return {"flow": self.net(image1, image2, self.ctx.params.iters)}

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        iters = self.ctx.params.iters
        return Forward(self.net, lambda net, image1, image2: net(image1, image2, iters))


def _lookup(k: CubinModule, f1: torch.Tensor, f2: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Prepare native-width channels-last feature maps for the four pyramid levels."""
    b, c, h, w = f1.shape
    if c != 384 or f2.shape != f1.shape:  # noqa: PLR2004 - FlowSeek-T architecture
        msg = "FlowSeek-T needs two matching 384-channel feature maps"
        raise ValueError(msg)
    left = f1.to(dtype=torch.float16, memory_format=torch.channels_last)
    levels = raft_flow.feature_pyramid(f2, 4)

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        if coords.shape != (b, 2, h, w) or coords.device != left.device or coords.dtype != torch.float32:
            msg = "FlowSeek coordinates must be float32 BCHW pixel coordinates on the feature device"
            raise ValueError(msg)
        out = left.new_empty((b, h, w, 324))
        k.launch("lookup", (h * w, b, 4), (128, 1, 1), left, *levels, coords.contiguous(), out, h, w, 1 / math.sqrt(c))
        return out.permute(0, 3, 1, 2)

    return lookup


def _update_half(
    block: BasicUpdateBlock, net: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor, flow: torch.Tensor
) -> torch.Tensor:
    """`BasicUpdateBlock.forward` with [hidden | context | motion] in one fp16 channels-last buffer.

    Under autocast `cat` promotes to the fp32 flow channels, so upstream builds each 768-channel refine input in fp32
    and the block casts it back; every consumer rounds it to fp16 first, so the result is the same.
    """
    b, d, h, w = net.shape
    ci = inp.shape[1]
    motion = block.encoder(flow, corr)
    x = net.new_empty((b, h, w, d + ci + motion.shape[1]), dtype=torch.float16).permute(0, 3, 1, 2)
    x[:, d : d + ci] = inp
    x[:, d + ci :] = motion
    del motion
    for blk in block.refine:
        x[:, :d] = net
        net = blk(x)
    return net


class Kernels(Portable):
    """Portable FP16 network with native-width on-demand correlation and fused convex flow upsampling."""

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the CUDA correlation kernel."""
        super().__init__(ctx)
        fold_resnet_batchnorms(self.net)
        for m in self.net.modules():
            if isinstance(m, BasicBlock):
                override(m, cudnn_hacc.raft_block)
            elif isinstance(m, ResNetFPN):
                cudnn_hacc.join_act(m)
        half_weights(self.net)  # reuse cast weights across the depth encoder and recurrent updates
        cudnn_hacc.load(ctx.device)
        prepare_motion(self.net.update_block.encoder)
        cudnn_hacc.route_convs(self.net.modules())
        self.k = flowseek_corr.load(ctx.device)
        gemms = dpt_fused.load(ctx.device)
        use_fast_vit(self.net.dav2.pretrained, fused=gemms)  # fp16: flash attention, fused GEMMs
        for block in cast("Iterable[ConvNextBlock]", self.net.update_block.refine):
            fuse_convnext(block, gemms)
        override(self.net.update_block, _update_half)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a batch, with on-demand correlation."""
        return {
            "flow": self.net(
                image1, image2, self.ctx.params.iters, lambda a, b: _lookup(self.k, a, b), flow_upsample.convex
            )
        }

    module = Runner.module


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, cache_mb=1024)}
