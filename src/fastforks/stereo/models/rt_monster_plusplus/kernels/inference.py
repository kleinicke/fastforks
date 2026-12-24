"""Kernels inference path for RT-MonSter++ (general: any input size /32, no per-size compilation / tuning).

The portable path (`net/inference.py` `forward_fast`: fp16 weights, fp16 autocast, NHWC) on the shared kernels:
  - the Depth Anything V2 ViT-S as the fp16 DINOv2 of `fastforks.shared.depth_anything_v2` (`use_fast_vit`:
    fused GEMMs, `fastbb` flash attention)
  - every other conv with the bias / BatchNorm / activation in its epilogue (`fvm_conv`, else a cuDNN
    graph of `cudnn_hacc` and `igev`; `fastforks.shared.cnn_kernels.prepare_generic`: conv -> BN -> act runs as one
    kernel). fp32 inputs (disparities, lookups) are cast to fp16 as by autocast; no conv runs in the fp32 regions
  - activations behind a conv / InstanceNorm join its epilogue (`fuse_acts`, `BasicConv`, the disparity heads)
  - the ConvGRUs as one z|r conv + the q conv with the gate math in their epilogues (`gru_conv`); the motion encoders
    and the coarser state's interpolation write straight into the GRU inputs
The disparity states, the lookups, the mono scale / shift fit, the warps and the upsampling stay fp32 as portable.
"""

from collections.abc import Sequence

import torch
from torch import nn

from fastforks._core.patch import base_type, override
from fastforks.kernels import dpt_fused, monster_gwc, stereo_ops
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels.igev import (
    basic_conv_in_forward,
    conv_gru,
    disp_head,
    merge_gru_zr,
    motion_fill,
    motion_part,
    prepare_basic_conv,
)
from fastforks.shared.depth_anything_v2 import use_fast_vit

from ..net import submodule, update
from ..net.inference import _flaws, forward_fast, prepare
from ..net.monster import Monster


def _context(inp: list, i: int) -> torch.Tensor:
    """Level `i`'s GRU context [cz | cr | cq] as one map: the forward's three slices of it are joined at the first use."""
    if not isinstance(inp[i], torch.Tensor):
        inp[i] = torch.cat(inp[i], 1)
    return inp[i]


def _update_forward(
    self: nn.Module,
    net: list,
    inp: list,
    corr: torch.Tensor,
    disp: torch.Tensor,
    disp_mono: torch.Tensor,
    iter04: bool = True,
    iter08: bool = True,
    iter16: bool = True,
) -> tuple[list, torch.Tensor, torch.Tensor]:
    """`BasicMultiUpdateBlock`: one scale's GRU, the motion encoder and the coarser state written into its input."""
    i = 0 if iter04 else 1 if iter08 else 2
    enc, gru, head, mask = (
        (self.encoder4, self.gru04, self.disp_head_4x, self.mask_feat_4),
        (self.encoder8, self.gru08_m, self.disp_head_8x, self.mask_feat_8),
        (self.encoder16, self.gru16_m, self.disp_head_16x, self.mask_feat_16),
    )[i]
    c, d, m = (
        (enc.convc1, enc.convc2, corr),
        (enc.convd1, enc.convd2, disp),
        (enc.convd1_mono, enc.convd2_mono, disp_mono),
    )
    coarser = [("interp", net[i + 1])] if i < 2 else []
    conv_gru(gru, net[i], _context(inp, i), [motion_part(enc.conv, disp, c, d, m), *coarser])
    return net, mask(net[i]), disp_head(head, net[i])


def _update_mix2_forward(
    self: nn.Module,
    net: list,
    inp: list,
    flaw_stereo: torch.Tensor,
    disp: torch.Tensor,
    corr: torch.Tensor,
    flaw_mono: torch.Tensor,
    disp_mono: torch.Tensor,
    corr_mono: torch.Tensor,
    *,
    iter08: bool,
    iter16: bool,
) -> tuple[list, torch.Tensor, torch.Tensor]:
    """`BasicMultiUpdateBlock_mix2`'s 1/4 update, as `_update_forward`."""
    stereo = motion_fill(self.encoder, disp, torch.cat([corr, flaw_stereo], 1))
    mono = motion_fill(self.encoder, disp_mono, torch.cat([corr_mono, flaw_mono], 1), "_mono")
    conv_gru(self.gru04, net[0], _context(inp, 0), [stereo, mono, ("interp", net[1])])
    return net, self.mask_feat_4(net[0]), disp_head(self.disp_head, net[0])


def prepare_part(part: nn.Module, device: torch.device) -> None:
    """Route the convs, norms, activations and update blocks of an fp16 channels-last `part` through the kernels."""
    for m in part.modules():
        t = base_type(m)
        if t is submodule.BasicConv:
            prepare_basic_conv(m)
        elif t is submodule.BasicConv_IN:
            override(m, basic_conv_in_forward)
        elif t is update.BasicMultiUpdateBlock:
            override(m, _update_forward)
        elif t is update.BasicMultiUpdateBlock_mix2:
            override(m, _update_mix2_forward)
    merge_gru_zr(*[m for m in part.modules() if base_type(m) is update.ConvGRU])
    cnn_kernels.fuse_acts(part)
    cnn_kernels.prepare_generic(part, device)


@torch.no_grad()
def prepare_kernels(model: Monster, device: torch.device) -> Monster:
    """The portable fp16 preparation, the fp16 DINOv2 and the convs on the fused kernels.

    Raises:
        KernelUnavailableError: A kernel library (or cuDNN) cannot be used on `device`.
        RuntimeError: No conv was routed through the kernels (the module tree changed).
    """
    cnn_kernels.load(device)
    stereo_ops.load(device)
    prepare(model, half=True, channels_last=True)
    use_fast_vit(model.mono_encoder, fused=dpt_fused.load(device))
    for name, child in model.named_children():
        if name != "mono_encoder":
            prepare_part(child, device)
    if not any(getattr(m, "_hacc", False) for m in model.modules()):
        msg = "RT-MonSter++ kernels: no conv was routed through the fused kernels"
        raise RuntimeError(msg)
    return model


def _flaws_kernels(feat_right: torch.Tensor, feat_left: torch.Tensor, disps: Sequence[torch.Tensor]) -> list:
    """`monster_gwc.warp_sub` per disparity (one pass from the fp16 channels-last maps: no fp32 NCHW copy of the
    right features, no fp32 warp output); the PyTorch path when the layout does not fit."""
    out = [monster_gwc.warp_sub(feat_right, feat_left, d) for d in disps]
    return out if all(o is not None for o in out) else _flaws(feat_right, feat_left, disps)


def forward_kernels(model: Monster, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The portable test-mode forward; returns the disparity [B, H, W] (fp32)."""
    return forward_fast(
        model, left, right, selective=monster_gwc.volume, upsample=stereo_ops.convex_upsample, flaws=_flaws_kernels
    )[:, 0]
