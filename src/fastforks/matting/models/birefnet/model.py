"""BiRefNet runners: weights -> network and the portable / kernels forward passes.

Inference as the HF model card: the image resized to `size x size` (bilinear, antialiased, as torchvision `Resize`),
ImageNet normalisation, the network's last prediction through a sigmoid, resized back to the image size (bicubic,
clamped to [0, 1]; upstream resizes the 8-bit mask with PIL's default bicubic filter).

`portable`: upstream's modules in plain PyTorch, fp32 or fp16 weights and activations (the authors' `half()`), SDPA
window attention in the Swin encoder (BiRefNet's `SDPA_enabled`). `kernels`: fp16 channels-last; each deformable
ASPP branch (offset and modulator convs as one conv, then the deformable conv with its BatchNorm and ReLU) runs the
fused `deform_conv` kernel (fp32 sampling and accumulation, no column buffer); the decoder's 1x1 convs run as cuDNN
fp16-accumulate convs (`cudnn_hacc`).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import override
from fastforks.kernels import bilinear_cl, birefnet_ops, cudnn_hacc, swin_attn, vit_gemm, window_norm
from fastforks.kernels import deform_conv as deform_kernels
from fastforks.matting._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap, swin_v1
from fastforks.shared.cnn_kernels import CL, Patched, bn_affine
from fastforks.shared.cuda_graphs import TunableImageGraph

from .net.birefnet import CAT_RESIZED, INTERPOLATE, SUM_CAT, BiRefNet
from .net.modules.aspp import ASPPDeformable, _ASPPModuleDeformable
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextvars import ContextVar

    from fastforks.matting._runner import Context


def _cpu_net(ctx: Context) -> BiRefNet:
    with ctx.checkpoint_build() as apply_state:
        net = BiRefNet(ctx.params.backbone)
        apply_state(net, ctx.state_dict())
    return net.eval()


class _Matting(TunableImageGraph, Runner):
    """Resize, normalise, network, sigmoid, resize back."""

    Params = Params
    sdpa_auto = "efficient,cudnn,math"  # Swin window attention: cuDNN rebuilds per shape (`fastforks.shared.sdpa`)
    net: BiRefNet
    dtype: torch.dtype

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[-1]

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bilinear", align_corners=False, antialias=True)
        y = self._net(scale(x, self.ctx.io).to(self.dtype)).float().sigmoid()
        y = F.interpolate(y, image.shape[-2:], mode="bicubic", align_corners=False)
        return {"alpha": y[:, 0].clamp(0, 1)}

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> alpha `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image, None)["alpha"])


class Portable(_Matting):
    """Upstream's modules in plain PyTorch, float32 or float16 (SDPA window attention)."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _cpu_net(ctx).to(ctx.device, self.dtype)
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (1080p 1.03x faster, RTX 5060 Ti, Windows; `Kernels` already runs channels-last)
            self.net.to(memory_format=torch.channels_last)


def _prepare_aspp(m: Patched) -> None:
    """One conv for offsets + modulator logits, packed weights, the BatchNorm as epilogue (call while fp32)."""
    dc = m.atrous_conv
    c = dc.regular_conv.weight.shape[1]
    if reason := deform_kernels.fit_reason(c, 1):
        msg = f"BiRefNet kernels: deformable conv {tuple(dc.regular_conv.weight.shape)}: {reason}"
        raise BackendUnavailableError(msg)
    oc, mc = dc.offset_conv, dc.modulator_conv
    om = torch.nn.Conv2d(c, oc.out_channels + mc.out_channels, oc.kernel_size, oc.stride, oc.padding)
    om.weight.data = torch.cat((oc.weight.data, mc.weight.data))
    om.bias = torch.nn.Parameter(torch.cat((oc.bias.data, mc.bias.data)))
    m._om = om  # noqa: SLF001 - fastforks attributes on upstream modules (moved to the device in `Kernels`)
    m._w = deform_kernels.pack_weight(dc.regular_conv.weight)  # noqa: SLF001
    m._s, m._t = bn_affine(m.bn, dc.regular_conv)  # noqa: SLF001 - fp32 epilogue
    # The merged conv owns the geometry. Only the packed weights and affine are needed on the GPU.
    del m.atrous_conv, m.bn
    override(m, _aspp_forward)


def _aspp_forward(self: Patched, x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """`relu(bn(deform_conv(x)))` with offsets and modulator from one conv, as one kernel."""
    x = x.contiguous(memory_format=CL)
    conv = self._om
    om = conv(x).contiguous(memory_format=CL)
    return deform_kernels.deform_conv(
        x, om, self._w, self._s.numel(), conv.kernel_size, conv.stride, conv.padding, (1, 1), 1, 2.0, self._s, self._t,
        deform_kernels.ACT_RELU, out=out,
    )  # fmt: skip


def _aspp_branches(self: Patched, x: torch.Tensor) -> torch.Tensor:
    """Write all branches directly into the next projection's input, including the broadcast global average."""
    b, _, h, w = x.shape
    x = x.contiguous(memory_format=CL)
    joined = torch.empty((b, self.conv1.in_channels, h, w), device=x.device, dtype=x.dtype, memory_format=CL)
    parts = joined.split(self.in_channelster, dim=1)
    for branch, part in zip((self.aspp1, *self.aspp_deforms), parts[:-1], strict=True):
        branch(x, out=part)
    parts[-1].copy_(self.global_avg_pool(x))
    return self.dropout(self.relu(self.bn1(self.conv1(joined))))


class Kernels(_Matting):
    """fp16 channels-last network, gather-based Swin blocks, the fused `deform_conv` kernel in the deformable ASPP.

    The Swin blocks' GEMMs run on `vit_gemm` (qkv / projection bias, the MLP's GELU / residual in the epilogues) and
    every GEMM accumulates in fp16 (1080p, RTX 5060 Ti: 102.9 -> 83.5 ms; qkv / projection off cuBLAS 62.9 -> 61.0 ms).
    The full-resolution detail branch (`ipt_blk1` and its part of the final projection) is one `birefnet_ops` kernel
    in float32. The decoder's 1x1 convs are GEMMs as well and accumulate in fp16 (`cudnn_hacc`, the bias in cuDNN's
    conv + bias plan where it has one; 1080p, RTX 5060 Ti: 54.6 -> 53.8 ms). Its 3x3 / 7x7 convs keep fp32
    accumulation: in fp16 they save 2.1 ms more with DIS-VD MAE / max F-beta unchanged, but move BiRefNet's alpha
    past its GPU golden bound (results/2026-12-21_birefnet_hacc.md).
    """

    def __init__(self, ctx: Context) -> None:
        """Build the network and convert the deformable branches."""
        super().__init__(ctx)
        deform_kernels.load(ctx.device)
        birefnet_ops.load(ctx.device)
        net = _cpu_net(ctx)
        dec = net.decoder
        detail = None
        if dec.config.dec_ipt:  # folded from the float32 weights, before the fp16 cast
            proj, blk = cast("torch.nn.Conv2d", dec.conv_out1[0]), dec.ipt_blk1
            ipt = proj.weight[:, -blk.conv_out.out_channels :]
            detail = birefnet_ops.fold_detail(blk.conv1, blk.conv_out, ipt, proj.bias)
        for m in net.modules():
            if isinstance(m, _ASPPModuleDeformable):
                _prepare_aspp(m)
            elif isinstance(m, ASPPDeformable):
                override(m, _aspp_branches)
        self.dtype = torch.float16
        self.net = net.to(ctx.device, torch.float16).to(memory_format=CL)
        cudnn_hacc.load(ctx.device)
        for name, m in self.net.named_modules():
            pointwise = isinstance(m, torch.nn.Conv2d) and tuple(m.kernel_size) == (1, 1) and m.groups == 1
            if pointwise and not name.startswith("bb."):
                override(m, cudnn_hacc.module_conv_fused_bias)
        window_norm.load(ctx.device)
        attn = swin_attn if "swin_attn" in ctx.card.kernel_libs_on(ctx.device) else None
        swin_v1.fast(self.net.bb, gemm=vit_gemm.load(ctx.device), norm=window_norm, attn=attn)
        # the stage outputs as channels-last views: the multi-scale cats and the decoder convs read them without
        # an NCHW round trip (1080p Orin Nano: ~25 ms of layout copies)
        self.net.bb._out_channels_last = True  # noqa: SLF001
        # the fp16 channels-last resizes on 16-byte channel packs, same bits as PyTorch's NHWC kernel (1080p Orin
        # Nano: 529 -> 505 ms)
        bilinear_cl.load(ctx.device)
        for m in self.net.modules():
            if isinstance(m, _ASPPModuleDeformable):
                m._w, m._s, m._t = (v.to(ctx.device) for v in (m._w, m._s, m._t))  # noqa: SLF001
        if detail is not None:  # the fp16 decoder's row strips of ipt_blk1 as one kernel (net.birefnet.Decoder)
            self.net.decoder.detail_head = functools.partial(birefnet_ops.detail_head, weights=detail.to(ctx.device))

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        # The decoder only calls the common bilinear subset of the two signatures.
        resize = cast("ContextVar[Callable[..., torch.Tensor]]", INTERPOLATE)
        cat = cast("ContextVar[Callable[..., torch.Tensor] | None]", CAT_RESIZED)
        token, cat_token = resize.set(bilinear_cl.interpolate), cat.set(bilinear_cl.cat_resized)
        sum_token = SUM_CAT.set(True)
        try:
            with fp16_accumulate():  # the Swin patch-merging GEMMs
                return self.net(x)[-1]
        finally:
            SUM_CAT.reset(sum_token)
            cat.reset(cat_token)
            resize.reset(token)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
