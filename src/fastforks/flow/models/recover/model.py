"""ReCoVEr runners: weights -> network and the portable / kernels forward passes.

Both fold the encoders' batch norms into their convolutions and the ConvNeXt layer scales into the Linear before.
Portable on CUDA in float16 runs the whole network in fp16 channels-last (the flow state, the softmax of the
upsampling weights and the convex upsampling in float32); kernels adds fused GEMMs (the ConvNeXt MLPs) and
convolutions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits
from fastforks._core.patch import override
from fastforks.flow._raft import ConvNextBlock, convnext_mlp
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, dpt_fused, flow_upsample, recover_motion
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunablePairGraph

from .net import BasicBlock, CNBlock, InvertedResidual, ReCoVEr, ResNetFPN, SqueezeExcitation
from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context

    # `CNBlock.block`: conv, permute, LayerNorm, Linear, GELU, Linear, permute
    _CNBlockSeq = tuple[nn.Conv2d, nn.Module, nn.LayerNorm, nn.Linear, nn.Module, nn.Linear, nn.Module]


@torch.no_grad()
def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
    """`bn(conv(x))` -> `conv'(x)` (inference statistics)."""
    mean, var = cast("torch.Tensor", bn.running_mean), cast("torch.Tensor", bn.running_var)  # eval statistics
    w, b = fold_conv_bn(
        conv.weight.data, None if conv.bias is None else conv.bias.data, bn.weight.data, bn.bias.data, mean, var,
        bn.eps, div=True, order="centered", dtype=conv.weight.dtype,
    )  # fmt: skip
    conv.weight.data, conv.bias = w, nn.Parameter(b)


def fold_batchnorms(net: nn.Module) -> int:
    """Fold every conv -> batch norm pair of the encoders; returns how many."""
    n = 0
    for m in list(net.modules()):
        if isinstance(m, nn.Sequential):
            for i in range(len(m) - 1):
                conv, bn = m[i], m[i + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    _fold(conv, bn)
                    m[i + 1] = nn.Identity()
                    n += 1
        if isinstance(m, (BasicBlock, ResNetFPN)):
            pairs = [("conv1", "bn1")] + ([("conv2", "bn2")] if isinstance(m, BasicBlock) else [])
            for c, b in pairs:
                _fold(getattr(m, c), getattr(m, b))
                setattr(m, b, nn.Identity())
                n += 1
            if isinstance(m, BasicBlock) and m.downsample is not None:
                m.bn3 = nn.Identity()  # ty: ignore[invalid-assignment]  # folded with downsample.0 by the Sequential pass
    return n


def _cn_block(self: CNBlock, x: torch.Tensor) -> torch.Tensor:
    return x + self.block(x)  # layer scale folded into block[5] (`fold_layer_scales`)


def _convnext_block(self: ConvNextBlock, x: torch.Tensor) -> torch.Tensor:
    y = self.dwconv(x).permute(0, 2, 3, 1)
    y = self.pwconv2(self.act(self.pwconv1(self.norm(y))))  # gamma folded into pwconv2 (`fold_layer_scales`)
    return self.final(x + y.permute(0, 3, 1, 2))


_FUSED: list = []


def _cn_block_fused(self: CNBlock, x: torch.Tensor) -> torch.Tensor:
    b = cast("_CNBlockSeq", self.block)
    return convnext_mlp(_FUSED[0], x, b[2](b[0](x).permute(0, 2, 3, 1)), b[3], b[5])


def _convnext_block_fused(self: ConvNextBlock, x: torch.Tensor) -> torch.Tensor:
    y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
    return self.final(convnext_mlp(_FUSED[0], x, y, self.pwconv1, self.pwconv2))


def _fuse_mlps(net: nn.Module, device: torch.device) -> int:
    """Route the ConvNeXt MLPs (Linear-GELU-Linear + residual) through `dpt_fused` GEMM epilogues."""
    _FUSED[:] = [dpt_fused.load(device)]
    n = 0
    for m in net.modules():
        if isinstance(m, CNBlock):
            b = cast("_CNBlockSeq", m.block)
            ok, fn = b[3].in_features % 8 == 0, _cn_block_fused
        elif isinstance(m, ConvNextBlock):
            ok = m.pwconv1.in_features % 8 == 0 and m.pwconv1.out_features % 8 == 0
            fn = _convnext_block_fused
        else:
            continue
        if ok:
            override(m, fn)
            n += 1
    return n


@torch.no_grad()
def fold_layer_scales(net: nn.Module) -> int:
    """`gamma * linear(x)` -> `linear'(x)` in the ConvNeXt blocks (one multiply kernel less each); returns how many."""
    n = 0
    for m in net.modules():
        if isinstance(m, (CNBlock, ConvNextBlock)):
            scale, linear = (m.layer_scale, m.block[5]) if isinstance(m, CNBlock) else (m.gamma, m.pwconv2)
            linear = cast("nn.Linear", linear)
            g = scale.reshape(-1, 1)
            linear.weight.copy_(linear.weight * g)
            cast("torch.Tensor", linear.bias).copy_(cast("torch.Tensor", linear.bias) * g[:, 0])
            override(m, _cn_block if isinstance(m, CNBlock) else _convnext_block)
            n += 1
    return n


def _inverted_residual(self: InvertedResidual, x: torch.Tensor) -> torch.Tensor:
    """The block with the squeeze-excitation scale of one image in the projection's weight, the sum in its epilogue."""
    y, project = x, cast("nn.Conv2d", cast("nn.Sequential", self.block[-1])[0])
    weight = project.weight
    for layer in self.block[:-1]:
        if not isinstance(layer, SqueezeExcitation):
            y = layer(y)
            continue
        s = F.hardsigmoid(layer.fc2(F.relu(layer.fc1(y.mean((2, 3), keepdim=True)))))
        if y.shape[0] == 1:
            weight = weight * s
        else:
            y = y * s
    return cudnn_hacc.conv_half_acc(y, weight, project.bias, (0, 0), (1, 1), res=x if self.residual else None)


class Portable(TunablePairGraph, Runner):
    """Plain PyTorch: float32, or on CUDA the fp16 network (see the module docstring)."""

    dtypes = ("float32", "float16")
    Params = Params
    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti, Windows,
    # fp16, 8 pairs 480 x 640: mn 12.9 -> 6.6 ms per pair, kernels 14.1 -> 5.5; rn and cx gain 5-35 %), not at 720p
    batch_pixels = 1_300_000

    def __init__(self, ctx: Context) -> None:
        """Build the network, fold its batch norms, convert it."""
        super().__init__(ctx)
        self.net = ReCoVEr(ctx.params.arch)
        sd = {k: v for k, v in ctx.state_dict().items() if not k.startswith("fnet.")}  # unused by upstream
        check_fits(self.net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
        self.net.load_state_dict(sd)
        self.net.eval()
        fold_batchnorms(self.net)
        fold_layer_scales(self.net)
        dt = torch.float16 if ctx.dtype == "float16" else torch.float32
        self.layout = torch.channels_last if ctx.device.type == "cuda" else torch.contiguous_format
        self.net.to(ctx.device, dt).to(memory_format=self.layout)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        image1, image2 = (x.contiguous(memory_format=self.layout) for x in (image1, image2))
        with torch.autocast(image1.device.type, enabled=False):
            return {"flow": self.net(image1, image2, self.ctx.params.iters)}

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        iters = self.ctx.params.iters
        return Forward(self.net, lambda net, image1, image2: net(image1, image2, iters))


def _kernel_pair(_net: nn.Module, image1: torch.Tensor, image2: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    b, c, h, w = image1.shape
    out = torch.empty((b, 2 * c, h, w), dtype=dtype, device=image1.device, memory_format=torch.channels_last)
    return torch.cat((image1, image2), 1, out=out)


def _tile(self: nn.Module, _h: int, _w: int) -> torch.Tensor:
    return cast("torch.Tensor", self.correlation_tile)


def _motion(self: Any, flow: torch.Tensor, tile: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - prepared motion encoder
    relu = cudnn_hacc.conv_ops().RELU
    flo = cudnn_hacc.module_conv(self.convf2, cudnn_hacc.module_conv(self.convf1, flow, act=relu), act=relu)
    return recover_motion.pack(cudnn_hacc.conv_half_acc(flo, self.flow_weight, None, (1, 1), (1, 1)), tile, flow)


def _delta(self: Any, net: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - the prepared network
    """`ReCoVEr.delta`: the flow channels of the flow head."""
    head, out = self.flow_head[0], self.flow_head[2]
    y = cudnn_hacc.module_conv(head, net, act=cudnn_hacc.conv_ops().RELU)
    return cudnn_hacc.conv_half_acc(y, out.weight[:2], out.bias[:2], (1, 1), (1, 1))


def _mask(self: ReCoVEr, net: torch.Tensor) -> torch.Tensor:
    """The 1 x 1 mask projection (0.25 folded): per image a `dpt_fused` GEMM writing NCHW, then the fp32 bias add.

    That is the NCHW float32 layout `flow_upsample.convex` reads, without the cuBLAS workspace or layout copies. The
    pixels are the GEMM's N, which `dpt_fused` needs as a multiple of 8: an odd grid (375 x 1242 -> 47 x 156) gets
    zero pixel rows up to it, whose columns are dropped.
    """
    head = self.upsample_weight
    h = head[1](head[0](net))
    b, c, hh, ww = h.shape
    n = hh * ww
    hv = h.permute(0, 2, 3, 1).reshape(b, n, c)
    if n % 8:
        hv = F.pad(hv, (0, 0, 0, 8 - n % 8))
    w = cast("torch.Tensor", self.mask_weight)
    y = hv.new_empty((b, w.shape[0], hv.shape[1]))
    for i in range(b):
        _FUSED[0].gemm(w, hv[i], out=y[i])
    return torch.add(y[..., :n], cast("torch.Tensor", self.mask_bias)).view(b, -1, hh, ww)


_GRAPH_PIXELS = 1_100_000  # fixed: pairs x padded H x W; the pass's few hundred launches bound smaller calls
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Portable):
    """Portable's fp16 network with fused GEMMs and convolutions.

    A repeated call shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager pass
    is launch-bound there.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its dense convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        if cudnn_hacc.route_convs(self.net.modules()) == 0:
            msg = "ReCoVEr kernels: no conv routed through cudnn_hacc"
            raise RuntimeError(msg)

        if ctx.dtype == "float16":
            _fuse_mlps(self.net, ctx.device)
            for m in self.net.cnet.modules():
                if isinstance(m, BasicBlock):
                    override(m, cudnn_hacc.raft_block)
                elif isinstance(m, InvertedResidual):
                    override(m, _inverted_residual)
            proj = cast("nn.Conv2d", self.net.upsample_weight[2])
            w, b = proj.weight.detach()[:, :, 0, 0], cast("torch.Tensor", proj.bias).detach()
            self.net.register_buffer("mask_weight", (0.25 * w).contiguous(), persistent=False)
            self.net.register_buffer("mask_bias", (0.25 * b.float())[:, None], persistent=False)
            override(self.net, _mask, "mask")
        encoder = self.net.update_block.encoder
        with torch.inference_mode():
            tile = encoder.corr_term(5, 5).contiguous(memory_format=torch.channels_last)
            encoder.register_buffer("correlation_tile", tile, persistent=False)
            channels = encoder.convf2.out_channels
            weight = encoder.conv.weight[:, -channels:].contiguous(memory_format=torch.channels_last)
            encoder.register_buffer("flow_weight", weight, persistent=False)
        override(encoder, _tile, "corr_term")
        override(encoder, _motion)
        override(self.net, _kernel_pair, "pair")
        override(self.net, _delta, "delta")
        self.net.upsample = flow_upsample.convex
        self._graphs = SmallShapeGraphs(
            self._eager,
            pixels=_GRAPH_PIXELS,
            graphs=_GRAPHS,
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
        )

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self._graphs(image1, image2)}

    def _eager(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        with torch.autocast(image1.device.type, enabled=False):
            return self.net(image1, image2, self.ctx.params.iters)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: kernel launches."""
        return Runner.module(self)


class _OnePair(Portable):
    """Portable for the MLX graph port: one pair per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OnePair)}
