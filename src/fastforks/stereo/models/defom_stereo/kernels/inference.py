"""Kernels inference path for DEFOM-Stereo (general: any input size, no per-size compilation / tuning).

Port of our DEFOM fork's `cuda-kernels` branch (core/defom_fast.py @ 0bd7847, DEFOM_FAST=max) on the shared kernel
libraries.

`prepare_kernels(model, device)`, then `forward_kernels(model, left, right, iters, scale_iters)` (images `[1, 3, H, W]`,
0..255, multiple of 32):
  - Depth Anything V2 ViT-L + DPT in fp16: the ViT as the fastbb fp16 ViT (flash kernel, fused GEMMs), the
    DPT heads on fused convs, the feature head on scaled maps (`encoder.prepare_encoders`)
  - fnet / cnet as fp16 NHWC encoders (`encoder.py`: folded BatchNorm, fastbb instance norm with fused ReLU / residual
    tails, convs through `cudnn_hacc`)
  - everything from the context outputs on in pure fp16 NHWC: update + scale-update blocks and the context convs on
    `cnn_kernels` convs, merged z|r GRU convs with fused epilogues (gates and state update fused), pool / interp
    written straight into the GRU inputs, motion conv written into the GRU buffers
  - the correlation volume as one fp32 batched GEMM, its lookup (2 levels x 9 taps, or 8 scales x 5 taps) as one
    kernel writing the fp16 NHWC input of the motion encoder (no grid_sample / cat / permute)
  - fp32 disparity state, convex upsampling only after the last iteration, fnet one view at a time for large inputs
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import override
from fastforks.kernels import dpt_fused
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep
from fastforks.shared.cnn_kernels.igev import disp_head, gru_init, merge_gru_zr, motion_fill, update_grus
from fastforks.shared.depth_anything_v2 import use_fast_vit

from ..net.dpt import _resize
from ..net.utils import get_danv2_io_size
from .encoder import prepare_encoders

if TYPE_CHECKING:
    from collections.abc import Sequence

SEQ_FNET_PIXELS = 2_000_000  # fnet runs one view at a time above this input size (lower peak memory, same result)


# ------------------------------------------------------------------------------------------------ GRU
def _update(blk: nn.Module, net: list, ctx: list, corr: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    grus = (blk.gru08, blk.gru16, blk.gru32)
    update_grus(grus, net, ctx, [motion_fill(blk.encoder, disp.half(), corr)])
    return disp_head(blk.disp_head, net[0]).float()


# ------------------------------------------------------------------------------------------------ correlation
class Corr:
    """CorrBlock1D (reg, fp32): all-pairs volume per row (fp32 batched GEMM = upstream einsum) + 2-level pyramid; the
    lookups for the normal (2 levels x (2r+1)) and the scale (len(scale_list) x (2sr+1)) iterations are one kernel."""

    def __init__(
        self, fmap1: torch.Tensor, fmap2: torch.Tensor, radius: int, scale_list: torch.Tensor, scale_radius: float
    ) -> None:
        _, d, h, w = fmap1.shape
        f1 = fmap1[0].float().permute(1, 2, 0)  # [H, W, D]
        f2 = fmap2[0].float().permute(1, 0, 2)  # [H, D, W]
        self.c0 = torch.bmm(f1, f2).div_(float(d) ** 0.5)  # [H, W1, W2]
        self.c1 = F.avg_pool2d(self.c0.view(h * w, 1, 1, w), [1, 2], stride=[1, 2]).view(h, w, w // 2)
        self.h, self.w, self.r, self.sr = h, w, radius, scale_radius
        self.scales = scale_list
        nch = (2 * (2 * radius + 1), len(scale_list) * (2 * scale_radius + 1))
        self.cpad = tuple((c + 7) // 8 * 8 for c in nch)  # lookup buffer widths: input channels of convc1, padded

    def __call__(self, disp: torch.Tensor, *, scaling: bool) -> torch.Tensor:
        c = self.cpad[1 if scaling else 0]
        out = torch.empty((1, c, self.h, self.w), device=disp.device, dtype=torch.float16, memory_format=CL)
        p = self.h * self.w
        cnn_kernels.kernels(disp.device).launch(
            "defom_lookup", *linear(p * c), self.c0, self.w, self.c1, self.w // 2, disp.contiguous(), self.w,
            self.scales, self.scales.numel(), out, c, p, self.sr if scaling else self.r, 1 if scaling else 0,
        )  # fmt: skip
        return out


# ------------------------------------------------------------------------------------------------ prepare / forward
def _prep_block(blk: nn.Module, cpad: torch.Tensor) -> None:
    merge_gru_zr(blk.gru08, blk.gru16, blk.gru32)
    c1 = blk.encoder.convc1  # 1x1 on the lookup: input channels zero-padded to the lookup buffer width
    if c1.weight.shape[1] != cpad:
        w = c1.weight.data
        c1.weight.data = torch.cat([w, w.new_zeros(w.shape[0], cpad - w.shape[1], 1, 1)], 1)
        c1.in_channels = cpad


def _stream_depth_features(
    module: nn.Module,
    features: Sequence[tuple[torch.Tensor, torch.Tensor]],
    patch_h: int,
    patch_w: int,
    out_h: int,
    out_w: int,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Build the pyramid coarse to fine and retain only the left view for the context encoder."""
    batch = features[0][0].shape[0]
    context = []
    path = None
    for scale in (3, 2, 1, 0):
        patch, cls = features[scale]
        if module.use_clstoken:
            readout = cls.unsqueeze(1).expand_as(patch)
            patch = module.readout_projects[scale](torch.cat((patch, readout), -1))
        tokens = patch.transpose(1, 2).reshape(batch, patch.shape[-1], patch_h, patch_w)
        resized = _resize(module.resize_layers[scale], module.projects[scale](tokens))
        layer = getattr(module.scratch, f"layer{scale + 1}_rn")(resized)
        del resized
        y = F.interpolate(layer, (out_h // 2**scale, out_w // 2**scale), mode="bilinear", align_corners=True)
        del layer
        refine = getattr(module.scratch, f"refinenet{scale + 1}")
        size = (out_h // 2 ** (scale - 1), out_w // 2 ** (scale - 1)) if scale else None
        path = refine(y, size=size) if path is None else refine(path, y, size=size)
        if scale < 3:
            context.append(y[: batch // 2].clone())
        del y
    assert path is not None
    return context[::-1], path[: batch // 2], path[batch // 2 :]


def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval) for `forward_kernels`."""
    cnn_kernels.load(device)  # raises if a library is unusable: no silent fallback to PyTorch convs
    model.eval()
    a = model.args
    if not (a.n_gru_layers == 3 and a.n_downsample == 2 and a.corr_levels == 2 and list(a.hidden_dims) == [128] * 3):
        msg = "DEFOM kernels path: 3 GRU levels, n_downsample 2, 2 correlation levels, hidden dims 128 only"
        raise ValueError(msg)
    model.register_buffer(
        "lookup_scales", torch.tensor(a.scale_list, device=device, dtype=torch.float32), persistent=False
    )
    pretrained = model.defomencoder.depth_anything.pretrained
    use_fast_vit(pretrained, fused=dpt_fused.load(device))
    prepare_encoders(model)  # DPT heads, fnet / cnet: fp16 NHWC, folded BN, fastbb instance norm, fused convs
    override(model.defomencoder.depth_anything.depth_feat, _stream_depth_features)
    nch = (2 * (2 * a.corr_radius + 1), len(a.scale_list) * (2 * a.scale_corr_radius + 1))
    cpad = tuple((c + 7) // 8 * 8 for c in nch)
    _prep_block(model.update_block, cpad[0])
    _prep_block(model.scale_update_block, cpad[1])
    cnn_kernels.prepare_convs(model.update_block)
    cnn_kernels.prepare_convs(model.scale_update_block)
    cnn_kernels.prepare_convs(model.context_zqr_convs)


@torch.no_grad()
def forward_kernels(
    self: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32, scale_iters: int = 8
) -> torch.Tensor:
    """DEFOMStereo.forward (test mode) with the kernels: returns the disparity `[1, 1, H, W]`."""
    a = self.args
    image1 = ((image1 - self.mean) / self.std).contiguous()
    image2 = ((image2 - self.mean) / self.std).contiguous()
    _, _, h, w = image1.shape
    sizes = get_danv2_io_size(h, w, a.n_downsample)
    d_features, dfeat1, dfeat2, disp = self.defomencoder([image1, image2], sizes)
    cnet_list = self.cnet(image1, d_features)
    del d_features
    if h * w > SEQ_FNET_PIXELS:  # instance norm is per image: the same result, a lower peak
        fmap1 = self.fnet([image1], [dfeat1])[0]
        del dfeat1
        fmap2 = self.fnet([image2], [dfeat2])[0]
        del dfeat2
    else:
        fmap1, fmap2 = self.fnet([image1, image2], [dfeat1, dfeat2])
        del dfeat1, dfeat2
    net, ctx = gru_init(cnet_list, self.context_zqr_convs)
    del cnet_list
    corr = Corr(fmap1, fmap2, a.corr_radius, self.lookup_scales, a.scale_corr_radius)
    del fmap1, fmap2
    disp = disp.float().contiguous()
    lim = 2 ** (a.corr_levels - 1) * a.corr_radius
    for itr in range(iters):
        scaling = itr < scale_iters
        look = corr(disp, scaling=scaling)
        if scaling:
            disp = F.relu6(torch.exp(0.25 * _update(self.scale_update_block, net, ctx, look, disp))) * disp
        else:
            disp = disp + torch.clamp(_update(self.update_block, net, ctx, look, disp), -lim, lim)
    del corr
    m = (self.scale_update_block if iters <= scale_iters else self.update_block).mask
    mask = conv_ep(m[2], conv_ep(m[0], net[0], act=ACT["relu"]))
    return self.upsample_flow(disp, 0.25 * mask.float())
