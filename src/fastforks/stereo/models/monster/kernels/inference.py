"""Kernels inference path for MonSter (general: any input size, no per-size compilation / tuning).

Port of our MonSter fork's `cuda-kernels` branch (core/monster_fast.py `prepare_monster` / `forward_fast` @ 25aad02,
the stereo-zoo configuration: MONSTER_REMP=fast, FASTBB_VIT=hh-g1) on the shared kernel libraries.

`prepare_kernels(model, device)`, then `forward_kernels(model, left, right, iters)` (images `[1, 3, H, W]`, 0..255, multiple
of 32):
  - the IGEV kernels machinery (`fastforks.shared.cnn_kernels`) for the whole model incl. the Depth Anything V2 DPT heads:
    pure fp16 NHWC weights, conv, BatchNorm (as an fp32 affine) and activation in one kernel
  - the DINOv2 ViT-L as the fastbb fp16 ViT (flash attention kernel with fp16 accumulation, fused GEMMs)
  - ConvGRUs with merged z|r convs and fused gates for the IGEV update block and both mixed update blocks; the mixed
    motion encoders read one [geometry lookup | flaw | 0] buffer per view and write straight into the GRU buffers
  - geometry / correlation lookup as one kernel on the fp16 level-0 volumes (level 1 pooled on the fly)
  - REMP in fp16 NHWC with BatchNorm / activations in the conv epilogues; warps, flaws and the final residual add fp32
  - fp32 disparity states, convex upsampling only where the result is used

Explicit PyTorch ops (not fallbacks; the kernel libraries have no such kernel): the group-wise correlation volume
(`gwc_volume_blocks` GEMMs, the fork used an `igev` kernel this build does not ship).

MonSter++ (same authors, the same kernels code in our forks) runs this forward and prepare with its own network
modules (`submodule`) and its `igevpp` correlation-volume kernel (`gwc_volume`).
"""

from collections.abc import Callable
from types import ModuleType

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import base_type, override
from fastforks.kernels import dpt_fused, stereo_ops, stereo_warp
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL
from fastforks.shared.cnn_kernels.igev import (
    GeoLookup,
    basic_conv_in_forward,
    gru_init,
    merge_gru_zr,
    motion_fill,
    prepare_basic_conv,
    refinement_unet,
    update_block,
)
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.stereo._volume import gwc_volume_blocks

from ..net import submodule
from ..net.inference import warp
from ..net.monster import compute_scale_shift
from ..net.submodule import disparity_regression

MIXED_ITERS = 7  # the last iterations update the stereo and the mono disparity (upstream)


def _h16(x: torch.Tensor) -> torch.Tensor:
    return x.half().contiguous(memory_format=CL)


# ------------------------------------------------------------------------------------------------ update blocks
def _update_mix(
    blk: nn.Module, net: list, ctx: list, d_own: torch.Tensor, own: torch.Tensor, d_oth: torch.Tensor, oth: torch.Tensor
) -> torch.Tensor:
    """BasicMultiUpdateBlock_mix2 (`update_block`) on the disparities and [corr | flaw | 0] buffers of both branches."""
    motion = [motion_fill(blk.encoder, d_own, own), motion_fill(blk.encoder, d_oth, oth, "_mono")]
    return update_block(blk, net, ctx, motion).float()


def _corr_flaw(
    geo: torch.Tensor, feature_right: torch.Tensor, feature_left: torch.Tensor, disp: torch.Tensor, buf: torch.Tensor
) -> torch.Tensor:
    """[geo lookup | warp(fr0, disp) - fl0 | 0] as one fp16 NHWC buffer (channels padded to a multiple of 8)."""
    g = geo.shape[1]
    if buf is None:
        c = (g + feature_left.shape[1] + 7) // 8 * 8
        buf = torch.empty(
            (1, c, geo.shape[2], geo.shape[3]), device=geo.device, dtype=torch.float16, memory_format=CL
        ).zero_()
    buf[:, :g].copy_(geo)
    stereo_warp.flaw_into(feature_right, feature_left, disp, buf[:, g : g + feature_left.shape[1]])
    return buf


# ------------------------------------------------------------------------------------------------ REMP
def remp_fast(
    R: int, disp_mono: torch.Tensor, disp_stereo: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """REMP.forward with fp16 NHWC convs; warps, flaws and the residual disparity add in fp32 (images in [-1, 1])."""
    fm = _h16(torch.cat([warp(right, disp_mono) - left, left], 1))
    fs = _h16(torch.cat([warp(right, disp_stereo) - left, left], 1))
    x = [R.conv1_mono(fm), R.conv2_mono(_h16(disp_mono)), R.conv1_stereo(fs), R.conv2_stereo(_h16(disp_stereo))]
    del fm, fs
    x = [R.conv_start(torch.cat(x, 1))]
    x = refinement_unet(R.RefinementBlock, x)
    low = R.LFE(x.float().mean((2, 3), keepdim=True))  # AP + LFE (1 x 1)
    x = torch.lerp(low.expand_as(x), x, R.LMC(x))  # (1 - motif) * low + motif * x
    return F.leaky_relu(disp_stereo + R.final_conv(x).float(), 0.01)


# ------------------------------------------------------------------------------------------------ forward
def _gwc_volume(left: torch.Tensor, right: torch.Tensor, maxdisp: int) -> torch.Tensor:
    return gwc_volume_blocks(left, right, maxdisp, 8)


@torch.no_grad()
def forward_kernels(
    self: nn.Module,
    image1: torch.Tensor,
    image2: torch.Tensor,
    iters: int = 32,
    *,
    gwc_volume: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor] = _gwc_volume,
    name: str = "MonSter",
    encode: Callable | None = None,
) -> torch.Tensor:
    """Monster test-mode forward with the kernels (see the module docstring); returns the disparity [1, 1, H, W]."""
    if image1.shape[0] != 1:
        raise ValueError(f"{name} kernels path: batch 1 only (fused GRU buffers)")
    D = self.args.max_disp // 4
    im1 = 2 * (image1 / 255.0) - 1.0
    im2 = 2 * (image2 / 255.0) - 1.0
    i1, i2 = _h16(im1), _h16(im2)

    depth_mono, fml, fmr = (self.infer_mono if encode is None else encode)(i1, i2)
    size = (int(depth_mono.shape[-2] * 0.25), int(depth_mono.shape[-1] * 0.25))
    disp_mono_4x = F.interpolate(depth_mono.float(), size=size, mode="bilinear", align_corners=False)
    del depth_mono

    # right view first: only its 1/4 features are kept
    features_right = self.feat_transfer(fmr)
    del fmr
    fr0 = torch.cat((features_right[0], self.stem_4(self.stem_2(i2))), 1)
    del features_right, i2
    match_right = self.desc(self.conv(fr0))
    features_left = self.feat_transfer(fml)
    stem_2x = self.stem_2(i1)
    del i1
    stem_4x = self.stem_4(stem_2x)
    stem_8x = self.stem_8(stem_4x)
    stem_16x = self.stem_16(stem_8x)
    features_left[0] = torch.cat((features_left[0], stem_4x), 1)
    match_left = self.desc(self.conv(features_left[0]))

    volume = self.corr_stem(gwc_volume(match_left, match_right, D))
    volume = self.corr_feature_att(volume, features_left[0])
    geo_encoding_volume = self.cost_agg(volume, features_left)
    del volume
    prob = F.softmax(self.classifier(geo_encoding_volume).squeeze(1).float(), dim=1)
    init_disp = disparity_regression(prob, D)
    del prob
    fl0 = features_left[0]
    del features_left

    cnet_list = self.feat_transfer_cnet(fml, [stem_16x, stem_8x, stem_4x])
    del fml, stem_8x, stem_16x, stem_4x
    net, ctx = gru_init(cnet_list, self.context_zqr_convs)  # `net` is updated in place
    del cnet_list
    net_mono = [x.clone() for x in net]

    geo_fn = GeoLookup(match_left, match_right, geo_encoding_volume, self.args.corr_radius)
    del geo_encoding_volume, match_left, match_right
    feature_left, feature_right = _h16(fl0), _h16(fr0)  # The warp and subtraction still run in FP32.
    del fl0, fr0

    ub, mix, mix_mono = self.update_block, self.update_block_mix_stereo, self.update_block_mix_mono
    disp = init_disp.float()
    cs = cm = None
    for itr in range(iters):
        if itr < iters - MIXED_ITERS:
            disp = disp + update_block(ub, net, ctx, [motion_fill(ub.encoder, disp.half(), geo_fn(disp))]).float()
            continue
        if itr == iters - MIXED_ITERS:
            for i in range(disp.shape[0]):
                scale, shift = compute_scale_shift(disp_mono_4x[i].clone().squeeze(1), disp[i].clone().squeeze(1))
                disp_mono_4x[i] = scale * disp_mono_4x[i] + shift
        cs = _corr_flaw(geo_fn(disp), feature_right, feature_left, disp, cs)
        cm = _corr_flaw(geo_fn(disp_mono_4x), feature_right, feature_left, disp_mono_4x, cm)
        d, dm = disp.half(), disp_mono_4x.half()
        disp = disp + _update_mix(mix, net, ctx, d, cs, dm, cm)
        disp_mono_4x = disp_mono_4x + _update_mix(mix_mono, net_mono, ctx, dm, cm, d, cs)

    mask, mask_mono = mix.mask_feat_4(net[0]), mix_mono.mask_feat_4(net_mono[0])
    del geo_fn, feature_left, feature_right, net, net_mono, ctx, cs, cm

    def up(dl: torch.Tensor, mask: torch.Tensor, stem: torch.Tensor) -> torch.Tensor:
        xspx = self.spx_2_gru(mask, stem)
        return stereo_ops.convex_upsample(dl, self.spx_gru(xspx))

    disp_up = up(disp, mask, stem_2x)
    disp_mono_up = up(disp_mono_4x, mask_mono, stem_2x)
    del stem_2x, mask, mask_mono
    return disp_up + remp_fast(self.REMP, disp_mono_up, disp_up, im1, im2)


# ------------------------------------------------------------------------------------------------ prepare
def prepare_kernels(
    model: nn.Module, device: torch.device, *, net_modules: ModuleType = submodule, name: str = "MonSter"
) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval) for forward_kernels.

    `net_modules`: the family's `net.submodule` (its BasicConv / BasicConv_IN classes)."""
    cnn_kernels.load(device)  # raises if a library is unusable: no silent fallback to PyTorch convs
    stereo_ops.load(device)
    model.eval()
    a = model.args
    if a.n_gru_layers != 3 or a.corr_levels != 2 or list(a.hidden_dims) != [128] * 3:
        raise ValueError(f"{name} kernels path: 3 GRU levels, 2 correlation levels, hidden dims 128 only")
    for blk in (model.update_block, model.update_block_mix_stereo, model.update_block_mix_mono):
        merge_gru_zr(blk.gru04, blk.gru08, blk.gru16)
    for m in model.modules():
        t = base_type(m)
        if t is net_modules.BasicConv:
            prepare_basic_conv(m)
        elif t is net_modules.BasicConv_IN:
            override(m, basic_conv_in_forward)
    conv_relu = base_type(model.REMP.conv_start)  # `refinement.BasicConv_now` of this family's `net`
    for m in model.REMP.modules():
        if base_type(m) is conv_relu:
            prepare_basic_conv(m, ACT["relu"])
    cnn_kernels.fuse_sequentials(model.REMP)
    cnn_kernels.fuse_acts(model.REMP)
    # the mixed motion encoders read [corr | flaw | 0] buffers padded to a multiple of 8 channels: pad convc1's input
    cin = (2 * (8 + 1) * (2 * a.corr_radius + 1) + 96 + 7) // 8 * 8
    for blk in (model.update_block_mix_stereo, model.update_block_mix_mono):
        for c in (blk.encoder.convc1, blk.encoder.convc1_mono):
            w = c.weight.data
            c.weight.data = torch.cat([w, w.new_zeros(w.shape[0], cin - w.shape[1], *w.shape[2:])], 1)
            c.in_channels = cin
    use_fast_vit(model.mono_encoder, fused=dpt_fused.load(device))
    cnn_kernels.patch_norms(model)  # remaining BatchNorms (DPT-free; REMP's) and bare InstanceNorms
    cnn_kernels.prepare_convs(model)
