"""ReCoVEr runners: weights -> network and the portable / kernels forward passes.

Both fold the encoders' batch norms into their convolutions and the ConvNeXt layer scales into the Linear before.
Portable on CUDA in float16 runs the whole network in fp16 channels-last (the flow state, the softmax of the
upsampling weights and the convex upsampling in float32); kernels adds fp16-accumulate GEMMs (the ConvNeXt MLPs)
and cuDNN fp16-accumulate convolutions.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import base_type, is_base, override
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, dpt_fused, dw_conv, flow_upsample, recover_motion
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs

from .net import BasicBlock, CNBlock, ConvNextBlock, InvertedResidual, ReCoVEr, ResNetFPN, SqueezeExcitation
from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context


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


def _mlp_fused(x: torch.Tensor, y: torch.Tensor, fc1: nn.Linear, fc2: nn.Linear) -> torch.Tensor:
    """`x + fc2(gelu(fc1(y)))` with `y` NHWC (rows contiguous) and `x` NCHW channels-last: two fused GEMMs."""
    f = _FUSED[0]
    b, h, w, c = y.shape
    hid = f.gemm(y.reshape(-1, c), fc1.weight, fc1.bias, act=f.gelu)
    res = x.permute(0, 2, 3, 1).reshape(-1, c)
    return f.gemm(hid, fc2.weight, fc2.bias, res=res).view(b, h, w, c).permute(0, 3, 1, 2)


def _dw_norm(conv: nn.Conv2d, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`norm(conv(x).permute(0, 2, 3, 1))`: one `dw_conv` or `recover_motion` kernel for a channels-last fp16 input."""
    w16 = getattr(conv, "dw_w16", None)
    if w16 is not None and x.is_contiguous(memory_format=torch.channels_last) and x.data_ptr() % 16 == 0:
        bias = cast("torch.Tensor", conv.bias)
        return dw_conv.dw7_layer_norm(x, w16, bias, norm.weight, norm.bias, norm.eps)  # ty: ignore[invalid-argument-type]
    taps = getattr(conv, "dw_taps", None)
    if taps is not None and x.is_contiguous(memory_format=torch.channels_last) and x.data_ptr() % 4 == 0:
        return recover_motion.dwconv7_layer_norm(x, taps, cast("torch.Tensor", conv.bias), norm)
    return norm(conv(x).permute(0, 2, 3, 1))


def _cn_block_fused(self: CNBlock, x: torch.Tensor) -> torch.Tensor:
    return _mlp_fused(x, _dw_norm(self.block[0], self.block[2], x), self.block[3], self.block[5])  # ty: ignore[invalid-argument-type]


def _convnext_block_fused(self: ConvNextBlock, x: torch.Tensor) -> torch.Tensor:
    return self.final(_mlp_fused(x, _dw_norm(self.dwconv, self.norm, x), self.pwconv1, self.pwconv2))


@torch.no_grad()
def _prepare_dw_norm(conv: nn.Conv2d, *, dw: bool) -> None:
    """Give a ConvNeXt 7 x 7 depthwise conv its taps for `_dw_norm`.

    fp16 `[7, 7, C]` for `dw_conv.dw7_layer_norm` if `dw` and C fits (1.6x faster at 1080x1920,
    results/kgap_trt/rcx_dwln), else fp32 `[49, C]` for `recover_motion.dwconv7_layer_norm`.
    """
    c = conv.out_channels
    if (
        conv.groups == c == conv.in_channels
        and conv.kernel_size == (7, 7)
        and conv.padding == (3, 3)
        and conv.stride == (1, 1)
        and conv.dilation == (1, 1)
        and conv.bias is not None
        and c % 32 == 0
        and c <= recover_motion.DWLN_CHANNELS
    ):
        if dw and c in dw_conv.LN_CHANNELS:
            conv.register_buffer("dw_w16", conv.weight[:, 0].permute(1, 2, 0).half().contiguous(), persistent=False)
            return
        taps = conv.weight[:, 0].float().permute(1, 2, 0).reshape(49, c).contiguous()
        conv.register_buffer("dw_taps", taps, persistent=False)


def _fuse_mlps(net: nn.Module, device: torch.device, *, dw: bool = False) -> int:
    """Route the ConvNeXt MLPs (Linear-GELU-Linear + residual) through `dpt_fused` GEMM epilogues.

    The 7 x 7 depthwise conv + LayerNorm before each runs as one `recover_motion` kernel.
    """
    _FUSED[:] = [dpt_fused.load(device)]
    n = 0
    for m in net.modules():
        if isinstance(m, CNBlock):
            ok, fn, conv = m.block[3].in_features % 8 == 0, _cn_block_fused, m.block[0]  # ty: ignore[unsupported-operator]
        elif isinstance(m, ConvNextBlock):
            ok = m.pwconv1.in_features % 8 == 0 and m.pwconv1.out_features % 8 == 0
            fn, conv = _convnext_block_fused, m.dwconv
        else:
            continue
        if ok:
            _prepare_dw_norm(conv, dw=dw)  # ty: ignore[invalid-argument-type]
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


def _hacc_forward(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    from fastforks.kernels.cudnn_hacc import conv_half_acc  # noqa: PLC0415 - kernels only

    return conv_half_acc(x.half(), self.weight, self.bias, list(self.padding), list(self.stride), fuse_bias=True)  # ty: ignore


def _hacc_convs(module: nn.Module) -> int:
    """Route every fp16 Conv2d (groups 1, dilation 1, zero padding) through cuDNN fp16-accumulate convs."""
    n = 0
    for m in module.modules():
        if (
            is_base(m, nn.Conv2d)
            and m.groups == 1
            and m.dilation == (1, 1)
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
            and m.weight.dtype == torch.float16
        ):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
            override(m, _hacc_forward)
            n += 1
    return n


_ACTS = {nn.ReLU: 1, nn.Hardswish: 4}  # fvm_conv epilogue codes


def _fvm_layer(seq: nn.Sequential) -> tuple:
    """A folded `_cna` (conv, Identity, act) as fvm_conv arguments: (depthwise, weight, bias, padding, stride, act)."""
    conv = cast("nn.Conv2d", seq[0])
    act = _ACTS[base_type(seq[2])] if len(seq) > 2 else 0  # noqa: PLR2004 - conv, folded norm, activation
    w = conv.weight.detach()
    dw = conv.groups > 1
    w = w[:, 0].permute(1, 2, 0).contiguous() if dw else w.contiguous(memory_format=torch.channels_last)
    return dw, w, cast("torch.Tensor", conv.bias).detach(), conv.padding, conv.stride, act


def _fvm_run(layer: tuple, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
    from fastforks._optimize import conv_ops  # noqa: PLC0415 - kernels only

    dw, w, b, pad, stride, act = layer
    if dw:
        return conv_ops.dwconv(x, w, b, stride, pad, act)
    return conv_ops.conv_fused(x, w, b, res, pad, stride, act)


def _inverted_residual(self: InvertedResidual, x: torch.Tensor) -> torch.Tensor:
    y, project = x, self.block[-1].fvm
    for layer in self.block[:-1]:
        if not isinstance(layer, SqueezeExcitation):
            y = _fvm_run(layer.fvm, y)  # ty: ignore[invalid-argument-type]
            continue
        s = F.hardsigmoid(layer.fc2(F.relu(layer.fc1(y.mean((2, 3), keepdim=True)))))
        if y.shape[0] == 1:  # the SE scale folded into the 1 x 1 projection's input channels
            project = (*project[:1], project[1] * s, *project[2:])  # ty: ignore[not-subscriptable]
        else:
            y = y * s
    return _fvm_run(project, y, x if self.residual else None)  # ty: ignore[invalid-argument-type]


def _cna_fvm(self: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    return _fvm_run(self.fvm, x)  # ty: ignore[invalid-argument-type]


def _basic_block(self: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """Both 3 x 3 convs with their ReLU on fvm_conv; `relu(identity + y)` in the projection's epilogue or one add.

    The block input is a ReLU output (the stem's or the previous block's), so without a projection the final ReLU of
    `x + y` (both >= 0) changes nothing.
    """
    from fastforks._optimize.conv_ops import conv_fused  # noqa: PLC0415 - kernels only

    y = x
    for conv in (self.conv1, self.conv2):
        y = conv_fused(y, conv.weight, conv.bias, None, conv.padding, conv.stride, 1)  # ty: ignore[invalid-argument-type]
    if self.downsample is None:
        return y.add_(x)
    ds = cast("nn.Conv2d", self.downsample[0])
    return conv_fused(x, ds.weight, ds.bias, y, ds.padding, ds.stride, 1)  # ty: ignore[invalid-argument-type]


def _fvm_resnet(net: ReCoVEr) -> None:
    """ResNet blocks on fvm_conv (ReLU and residual in the epilogues: 2.65 -> 1.72 ms a 64-channel 540 x 960 block)."""
    for m in net.cnet.modules():
        if isinstance(m, BasicBlock):
            override(m, _basic_block)


def _fvm_mobilenet(net: ReCoVEr) -> int:
    """MobileNetV3 blocks on fvm_conv: activations and the residual in the conv epilogues, fp32-acc depthwise."""
    feats = cast("nn.Sequential", net.cnet.features)
    n = 0
    for m in feats.modules():
        if isinstance(m, nn.Sequential) and isinstance(m[0], nn.Conv2d) and m[0].in_channels % 8 == 0:
            m.fvm = _fvm_layer(m)  # ty: ignore[invalid-assignment]
            n += 1
    for m in feats.modules():
        if isinstance(m, InvertedResidual):
            override(m, _inverted_residual)
    override(feats[-1], _cna_fvm)
    return n


class Portable(Runner):
    """Plain PyTorch: float32, or on CUDA the fp16 network (see the module docstring)."""

    dtypes = ("float32", "float16")
    Params = Params
    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti, Windows,
    # fp16, 8 pairs 480 x 640: mn 12.9 -> 6.6 ms per pair, kernels 14.1 -> 5.5; rn and cx gain 5-35 %), not at 720p
    batch_pixels = 1_300_000
    gacc = False  # fp16-accumulate GEMMs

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

    def accumulate(self) -> contextlib.AbstractContextManager[None]:
        """fp16-accumulate GEMMs for kernels."""
        return fp16_accumulate() if self.gacc else contextlib.nullcontext()

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        if not self.gacc:
            image1, image2 = (x.contiguous(memory_format=self.layout) for x in (image1, image2))
        with torch.autocast(image1.device.type, enabled=False), self.accumulate():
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
    flo = F.relu(self.convf2(F.relu(self.convf1(flow))))
    motion = F.conv2d(flo, self.flow_weight, padding=1)
    return recover_motion.pack(motion, tile, flow)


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
    """Portable's fp16 network with fp16-accumulate GEMMs and cuDNN fp16-accumulate convolutions.

    A repeated call shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager pass
    is launch-bound there.
    """

    gacc = True

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its dense convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        if _hacc_convs(self.net) == 0:
            msg = "ReCoVEr kernels: no conv routed through cudnn_hacc"
            raise RuntimeError(msg)

        if ctx.dtype == "float16":
            _fuse_mlps(self.net, ctx.device, dw="dw_conv" in ctx.card.kernel_libs_on(ctx.device))
            if ctx.params.arch == "mn":
                _fvm_mobilenet(self.net)
            elif ctx.params.arch == "rn":
                _fvm_resnet(self.net)
            proj = cast("nn.Conv2d", self.net.upsample_weight[2])
            w, b = proj.weight.detach()[:, :, 0, 0], cast("torch.Tensor", proj.bias).detach()
            self.net.register_buffer("mask_weight", (0.25 * w).contiguous(), persistent=False)
            self.net.register_buffer("mask_bias", (0.25 * b.float())[:, None], persistent=False)
            override(self.net, _mask, "mask")
        encoder = self.net.update_block.encoder
        with torch.inference_mode(), self.accumulate():
            tile = encoder.corr_term(5, 5).contiguous(memory_format=torch.channels_last)
            encoder.register_buffer("correlation_tile", tile, persistent=False)
            channels = encoder.convf2.out_channels
            weight = encoder.conv.weight[:, -channels:].contiguous(memory_format=torch.channels_last)
            encoder.register_buffer("flow_weight", weight, persistent=False)
        override(encoder, _tile, "corr_term")
        override(encoder, _motion)
        override(self.net, _kernel_pair, "pair")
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
        with torch.autocast(image1.device.type, enabled=False), self.accumulate():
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
