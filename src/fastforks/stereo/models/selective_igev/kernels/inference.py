"""Kernels inference path for Selective-IGEV (general: any input size, no per-size compilation / tuning).

Port of our Selective-Stereo fork's `cuda-kernels` branch (core/inference.py selective functions, igev_stereo.py
`forward_fast` @ 3b65b45) in its only validated configuration: half=True, half_acc=True,
channels_last=True, kernels=True.

prepare_kernels(model, device), then forward_kernels(model, left, right, iters) (images [1, 3, H, W], 0..255, /32):
  - pure fp16 weights once; BatchNorm kept as an fp32 per-channel affine applied in the conv epilogue (folding it into
    the fp16 weights loses precision); NHWC / NDHWC throughout, layout-preserving norms
  - convs: conv, bias / BN affine, residual and activation in one kernel (`fvm_conv`), transposed ones too, a few
    small ones as cuDNN graphs (`cudnn_hacc`); output channels zero-padded to a multiple of 8
  - ConvGRU without the 3 cats + 6 elementwise passes per level: merged z|r conv whose epilogue writes z and r*h into
    a second [r*h | x] buffer, the q conv updates h in place; pool / interp inputs written straight into the buffers
  - geometry-volume lookup as one kernel on the fp16 level-0 volumes (level 1 pooled on the fly): Midd-F geometry +
    correlation pyramids 2.9 GB -> 0.86 GB
  - context encoder full-resolution stage in row strips with a halo (exact; ~0.8 GB less at Midd-F)

The generic conv / norm machinery (the first three points) is `fastforks.shared.cnn_kernels`; this file holds the
IGEV-specific modules.
"""

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.kernels import stereo_ops
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import CL
from fastforks.shared.cnn_kernels.igev import (
    GeoLookup,
    disp_head,
    gru_inputs,
    gru_step,
    merge_gru_zr,
    motion_fill,
    patch_blocks,
    update_grus,
)
from fastforks.shared.igev_blocks.net import extractor, submodule
from fastforks.shared.igev_blocks.net.submodule import disparity_regression
from fastforks.stereo._volume import gwc_volume_blocks

STRIP_PIXELS = 2**20  # fixed: full-resolution context stem work per stripe


# ------------------------------------------------------------------------------------------------ selective GRU
CTX_CH = 128  # context (inp) channels at every GRU level (hidden_dims = [128] * 3)


def split_context(g: nn.Module, ci: int) -> None:
    """Split a RaftConvGRU's convs (fp32): the part that reads the context (`ci` channels after the hidden state,
    constant over the iterations) becomes a conv of its own, `g.context` -> [cz | cr | cq]; the per-iteration convs
    see [h | rest] only."""
    merge_gru_zr(g)
    hd, k = g.convq.out_channels, g.convq.kernel_size[0]
    g.context = nn.Conv2d(ci, 3 * hd, k, padding=k // 2, bias=False)
    g.context.weight.data = torch.cat([c.weight.data[:, hd : hd + ci] for c in (g.convzr, g.convq)])
    for c in (g.convzr, g.convq):
        c.weight.data = torch.cat([c.weight.data[:, :hd], c.weight.data[:, hd + ci :]], 1)
        c.in_channels -= ci


def _selective_gru(g: nn.Module, h: torch.Tensor, ctx: Sequence[torch.Tensor], parts: Sequence[Any]) -> None:
    """h <- att * small_gru(h) + (1 - att) * large_gru(h), in place; ctx = (small context, large context, att). Both
    GRUs share the [h | x] / [r*h | x] buffers (the second z|r conv only overwrites the r*h slice)."""
    small, bufs = torch.empty_like(h), gru_inputs(h, parts)
    gru_step(g.small_gru, h, ctx[0], *bufs, out=small)
    gru_step(g.large_gru, h, ctx[1], *bufs, blend=(small, ctx[2]))


@torch.no_grad()
def forward_kernels(self: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32) -> torch.Tensor:
    """IGEVStereo.forward_fast with the kernels: fp16 NHWC, disparity state + lookup coordinates + softmax /
    regression / upsampling in fp32, no host syncs in the loop, mask features only after the last iteration, the
    constant context part of the selective GRU convs computed once."""
    D = self.args.max_disp // 4
    im1 = (2 * (image1 / 255.0) - 1.0).half().contiguous(memory_format=CL)
    im2 = (2 * (image2 / 255.0) - 1.0).half().contiguous(memory_format=CL)

    fr = self.feature(im2)
    stem_4y = self.stem_4(self.stem_2(im2))
    match_right = self.desc(self.conv(torch.cat((fr[0], stem_4y), 1)))
    del fr, stem_4y, im2
    features_left = self.feature(im1)
    stem_2x = self.stem_2(im1)
    stem_4x = self.stem_4(stem_2x)
    features_left[0] = torch.cat((features_left[0], stem_4x), 1)
    del stem_4x
    match_left = self.desc(self.conv(features_left[0]))

    gwc_volume = gwc_volume_blocks(match_left, match_right, D, 8)
    gwc_volume = self.corr_stem(gwc_volume)
    gwc_volume = self.corr_feature_att(gwc_volume, features_left[0])
    geo_encoding_volume = self.cost_agg(gwc_volume, features_left)
    del gwc_volume, features_left
    prob = F.softmax(self.classifier(geo_encoding_volume).squeeze(1).float(), dim=1)
    init_disp = disparity_regression(prob, D)
    del prob

    geo_fn = GeoLookup(match_left, match_right, geo_encoding_volume, self.args.corr_radius)
    del geo_encoding_volume, match_left, match_right

    cnet_list = self.cnet(im1, num_layers=self.args.n_gru_layers)
    del im1
    net = [torch.tanh(x[0]) for x in cnet_list]  # hidden states, updated in place
    inp_list = [torch.relu(x[1]) for x in cnet_list]
    del cnet_list
    inp_list = [(self.cam(x) * x).contiguous(memory_format=CL) for x in inp_list]
    ub = self.update_block
    grus = (ub.gru04, ub.gru08, ub.gru16)
    ctx = [(g.small_gru.context(x), g.large_gru.context(x), self.sam(x)) for g, x in zip(grus, inp_list, strict=True)]
    del inp_list

    disp = init_disp.float()
    for _ in range(iters):
        update_grus(grus, net, ctx, [motion_fill(ub.encoder, disp.half(), geo_fn(disp))], _selective_gru)
        disp = disp + disp_head(ub.disp_head, net[0]).float()

    xspx = self.spx_2_gru(0.25 * ub.mask_feat_4(net[0]), stem_2x)
    return stereo_ops.convex_upsample(disp, self.spx_gru(xspx))


# ------------------------------------------------------------------------------------------------ prepare
def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval) for forward_kernels."""
    cnn_kernels.load(device)  # raises if a library is unusable: no silent fallback to PyTorch convs
    stereo_ops.load(device)
    model.eval()
    for g in (model.update_block.gru04, model.update_block.gru08, model.update_block.gru16):
        for sub in (g.small_gru, g.large_gru):
            split_context(sub, CTX_CH)
    patch_blocks(model, submodule, extractor, STRIP_PIXELS)
    cnn_kernels.patch_norms(model)  # remaining BatchNorms (incl. the backbone's BatchNormAct2d) and bare InstanceNorms
    cnn_kernels.prepare_convs(model)
