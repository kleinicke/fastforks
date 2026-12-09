"""FlowSeek runners: weights -> network and the portable forward pass."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, dpt_fused, dw_conv, flow_upsample, flowseek_corr, raft_flow
from fastforks.shared import cnn_kernels, mlx_wrap
from fastforks.shared.cnn_kernels import fold_bn
from fastforks.shared.depth_anything_v2 import sdpa_attention, use_fast_vit

from .net import BasicBlock, BasicUpdateBlock, ConvNextBlock, FlowSeek, ResNetFPN
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.kernels import CubinModule
    from fastforks.flow._runner import Context


class Portable(Runner):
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
        # fused attention, upstream's maths (1080x1920 kernels 146.4 -> 135.6 ms; results/kgap_trt/flowseek_vit)
        sdpa_attention(self.net.dav2)
        self.net.fp16 = ctx.dtype == "float16"
        self.net.eval().to(ctx.device)
        if ctx.device.type == "cuda" and self.net.fp16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (375x1242 85.3 -> 77.8 ms, peak 688 -> 629 MB RTX 5060 Ti, Windows); float32 stays NCHW
            self.net.to(memory_format=torch.channels_last)
            # fp16 resize of the DPT feature to the image size: no fp32 full-resolution map and cast (1080x1920
            # 166.1 -> 161.9 ms, peak 939 -> 602 MB over resident, kernels, RTX 5060 Ti; results/kgap_trt/flowseek_epi)
            self.net.half_resize = True

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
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
    levels = [f2.to(dtype=torch.float16, memory_format=torch.channels_last)]
    for _ in range(3):
        levels.append(F.avg_pool2d(levels[-1], 2))

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        if coords.shape != (b, 2, h, w) or coords.device != left.device or coords.dtype != torch.float32:
            msg = "FlowSeek coordinates must be float32 BCHW pixel coordinates on the feature device"
            raise ValueError(msg)
        out = left.new_empty((b, h, w, 324))
        k.launch("lookup", (h * w, b, 4), (128, 1, 1), left, *levels, coords.contiguous(), out, h, w, 1 / math.sqrt(c))
        return out.permute(0, 3, 1, 2)

    return lookup


_FUSED: list = []


def _refine_fused(block: ConvNextBlock, image: torch.Tensor) -> torch.Tensor:
    """`ConvNextBlock.forward` in fp16 end to end: LayerNorm, GELU MLP, layer scale and residual in GEMM epilogues.

    Autocast runs the LayerNorm in fp32 and casts its output, the MLP input and the residual sum back; here the tensors
    stay fp16 and the hidden layer is one GEMM + GELU. With `w_rsc` (dw_conv) the depthwise conv and the LayerNorm
    are one launch.
    """
    f = _FUSED[0]
    ln_w, ln_b, gamma, w_rsc = block._fused  # noqa: SLF001 - fp16 LayerNorm parameters, fp32 layer scale, [7, 7, C]  # ty: ignore[not-iterable]
    x = image if image.dtype == torch.float16 else image.half()
    x = x.contiguous(memory_format=torch.channels_last)
    b, c, h, w = x.shape
    with torch.autocast("cuda", enabled=False):
        if w_rsc is None:
            y = F.layer_norm(block.dwconv(x).permute(0, 2, 3, 1), (c,), ln_w, ln_b, block.norm.eps)
        else:
            bias = cast("torch.Tensor", block.dwconv.bias)  # checked in Kernels
            y = dw_conv.dw7_layer_norm(x, w_rsc, bias, ln_w, ln_b, block.norm.eps)
        hid = f.gemm(y.reshape(-1, c), block.pwconv1.weight, block.pwconv1.bias, act=f.gelu)
        res = x.permute(0, 2, 3, 1).reshape(-1, c)
        out = f.gemm(hid, block.pwconv2.weight, block.pwconv2.bias, scale=gamma, res=res)
        return block.final(out.view(b, h, w, c).permute(0, 3, 1, 2))


def _update_half(
    block: BasicUpdateBlock, net: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor, flow: torch.Tensor
) -> torch.Tensor:
    """`BasicUpdateBlock.forward` with [hidden | context | motion] in one fp16 channels-last buffer.

    Under autocast `cat` promotes to the fp32 flow channels, so upstream builds each 768-channel refine input in fp32
    and the block casts it back; every consumer rounds it to fp16 first, so the result is the same.
    """
    b, d, h, w = net.shape
    ci = inp.shape[1]
    motion = block.encoder(flow.half(), corr)  # convf1 casts the flow to fp16 under autocast anyway
    x = net.new_empty((b, h, w, d + ci + motion.shape[1]), dtype=torch.float16).permute(0, 3, 1, 2)
    x[:, d : d + ci] = inp
    x[:, d + ci :] = motion
    del motion
    for blk in block.refine:
        x[:, :d] = net
        net = blk(x)
    return net


def _hacc_conv(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`Conv2d` with fp16 accumulation (cuDNN half-compute plan), fp16 in and out, the bias in the epilogue."""
    x = x if x.dtype == torch.float16 else x.half()
    return cudnn_hacc.conv_half_acc(
        x,
        conv.weight,
        conv.bias,
        conv.padding,  # ty: ignore[invalid-argument-type]
        conv.stride,
        conv.dilation,
        fuse_bias=True,
    )


def _basic_block(block: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """`BasicBlock.forward` (BatchNorms folded) with the residual add and the last ReLU in one in-place pass."""
    y = block.relu(block.conv2(block.relu(block.conv1(x))))
    if block.downsample is not None:
        x = block.downsample(x)
    return raft_flow.bias_res_relu_(y, None, x)  # relu(y + x): the fp16 sum of `relu(x + y)`


def _fvm_relu(conv: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`relu(conv(x))` (3 x 3, fp16) in one fvm_conv launch: the bias and the ReLU in the epilogue."""
    from fastforks._optimize.conv_ops import conv_fused  # noqa: PLC0415 - kernels only

    conv = cast("torch.nn.Conv2d", conv)
    padding = cast("tuple[int, int]", conv.padding)
    return conv_fused(x, conv.weight, conv.bias, None, padding, conv.stride, 1)


def _fvm_block(block: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """`_basic_block` with both 3 x 3 convs + bias + ReLU on fvm_conv (bit-equal to cudnn_hacc at 1080p).

    The block input is a ReLU output (the stem's or the previous block's), so without a projection `relu(x + y)`
    (both >= 0) is the plain fp16 sum. With cutlass_conv (`conv2._bias32` set) the tail `relu(r + relu(conv2 + b))`
    is one launch per image (its act 3: the same fp16 roundings).
    """
    x = x if x.dtype == torch.float16 else x.half()
    y = _fvm_relu(block.conv1, x)
    r = x if block.downsample is None else block.downsample(x)  # the 1 x 1 projection stays fp32-accumulate
    conv2 = block.conv2
    b32 = conv2.__dict__.get("_bias32")
    if b32 is not None:
        o = cnn_kernels.conv_fused(conv2, y, None, b32, 3, res=r.contiguous(memory_format=torch.channels_last))
        if o is not None:
            return o
    y = _fvm_relu(conv2, y)
    return y.add_(x) if block.downsample is None else raft_flow.bias_res_relu_(y, None, r)


def _fvm_merge_head(head: torch.nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """`merge_head` with its first two conv + bias + ReLU on fvm_conv; the last conv (no ReLU) stays cudnn_hacc."""
    x = x if x.dtype == torch.float16 else x.half()
    return head[4](_fvm_relu(head[2], _fvm_relu(head[0], x)))


def _use_fvm(net: torch.nn.Module, device: torch.device, *, cutlass: bool) -> None:
    """Run the ResNet blocks and `merge_head` on fvm_conv; with `cutlass`, each block tail on cutlass_conv."""
    if cutlass:
        cnn_kernels.load(device)
    for m in net.modules():
        if isinstance(m, BasicBlock):
            override(m, _fvm_block)
            if cutlass:
                m.conv2._bias32 = cast("torch.Tensor", m.conv2.bias).detach().float()  # noqa: SLF001 - read by _fvm_block
    override(cast("torch.nn.Module", net.merge_head), _fvm_merge_head)


def _fold_batchnorms(net: torch.nn.Module) -> None:
    """Fold each ResNet BatchNorm of the motion-basis encoder into the convolution before it (the `bn` is then gone)."""
    for m in net.modules():
        if isinstance(m, ResNetFPN):
            fold_bn(m.conv1, m.bn1)
            m.bn1 = torch.nn.Identity()  # ty: ignore[invalid-assignment]
        elif isinstance(m, BasicBlock):
            fold_bn(m.conv1, m.bn1)
            fold_bn(m.conv2, m.bn2)
            m.bn1 = m.bn2 = torch.nn.Identity()  # ty: ignore[invalid-assignment]
            if m.downsample is not None:
                fold_bn(m.downsample[0], m.bn3)  # ty: ignore[not-subscriptable]
                m.bn3 = torch.nn.Identity()  # ty: ignore[invalid-assignment]


class Kernels(Portable):
    """Portable FP16 network with native-width on-demand correlation and fused convex flow upsampling."""

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the CUDA correlation kernel."""
        super().__init__(ctx)
        _fold_batchnorms(self.net)
        for m in self.net.modules():
            if isinstance(m, BasicBlock):
                override(m, _basic_block)
        half_weights(self.net)  # reuse cast weights across the depth encoder and recurrent updates
        cudnn_hacc.load(ctx.device)
        for m in self.net.modules():
            if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (3, 3):
                override(m, _hacc_conv)
        libs = ctx.card.kernel_libs_on(ctx.device)
        if "fvm_conv" in libs:  # conv + bias + ReLU in one launch
            _use_fvm(self.net, ctx.device, cutlass="cutlass_conv" in libs)
        self.k = flowseek_corr.load(ctx.device)
        _FUSED[:] = [dpt_fused.load(ctx.device)]
        if "fastbb" in libs:  # the fp16 ViT: flash attention, fp16-accumulate and fused-epilogue GEMMs
            use_fast_vit(self.net.dav2.pretrained, fused=_FUSED[0])
        if "dw_conv" in libs:  # 7 x 7 depthwise conv + LayerNorm in one launch (results/kgap_trt/flowseek_dwln)
            dw_conv.load(ctx.device)
        for block in self.net.update_block.refine:
            if block.pwconv1.in_features % 8 == 0 and block.pwconv1.out_features % 8 == 0:  # ty: ignore[unresolved-attribute, unsupported-operator]
                dw = block.dwconv.weight.detach()  # ty: ignore[call-non-callable, unresolved-attribute]
                fits = "dw_conv" in libs and dw.shape[0] in dw_conv.LN_CHANNELS and block.dwconv.bias is not None  # ty: ignore[unresolved-attribute]
                block._fused = (  # noqa: SLF001  # ty: ignore[invalid-assignment]
                    block.norm.weight.detach().half(),  # ty: ignore[call-non-callable, unresolved-attribute]
                    block.norm.bias.detach().half(),  # ty: ignore[call-non-callable, unresolved-attribute]
                    block.gamma.detach().float().contiguous(),  # ty: ignore[call-non-callable]
                    dw[:, 0].permute(1, 2, 0).half().contiguous() if fits else None,
                )
                override(block, _refine_fused)
        override(self.net.update_block, _update_half)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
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
