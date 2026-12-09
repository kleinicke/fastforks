"""Kernels inference path for Selective-IGEV (general: any input size, no per-size compilation / tuning).

Port of our Selective-Stereo fork's `cuda-kernels` branch (core/inference.py selective functions, igev_stereo.py
`forward_fast` @ 3b65b45) in its only validated configuration: half=True, half_acc=True,
channels_last=True, kernels=True.

prepare_kernels(model, device), then forward_kernels(model, left, right, iters) (images [1, 3, H, W], 0..255, /32):
  - pure fp16 weights once; BatchNorm kept as an fp32 per-channel affine applied in the conv epilogue (folding it into
    the fp16 weights loses precision); NHWC / NDHWC throughout, layout-preserving norms
  - convs: fp16-accumulate cuDNN graphs (`cudnn_hacc`, also for ConvTranspose2d/3d as conv_dgrad); output channels
    zero-padded to a multiple of 8; bias / BN affine / residual / activation as one `igev` epilogue kernel
  - conv + epilogue as one CUTLASS kernel (`cutlass_conv`) for >= 128 output channels and, in the context encoder, the
    64/96-channel convs (narrow tiles, ResidualBlock tail fused); a geometry the CUTLASS kernel does not support runs on cuDNN
  - ConvGRU without the 3 cats + 6 elementwise passes per level: merged z|r conv whose epilogue writes z and r*h into
    a second [r*h | x] buffer, the q conv updates h in place; pool / interp inputs written straight into the buffers
  - geometry-volume lookup as one kernel on the fp16 level-0 volumes (level 1 pooled on the fly): Midd-F geometry +
    correlation pyramids 2.9 GB -> 0.86 GB
  - context encoder full-resolution stage in row strips with a halo (exact; ~0.8 GB less at Midd-F)

The generic conv / norm machinery (the first three points) is `fastforks.shared.cnn_kernels`; this file holds the
IGEV-specific modules.
"""

import types
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks.kernels import stereo_ops
from fastforks.kernels.cutlass_conv import ConvEpiArgs
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep, cutlass, epilogue, fused_cfg
from fastforks.shared.cnn_kernels.igev import (
    GeoLookup,
    conv_gru_fast,
    motion_encoder_fast,
    patch_blocks,
)
from fastforks.shared.igev_blocks.net import extractor, submodule
from fastforks.shared.igev_blocks.net.submodule import disparity_regression
from fastforks.stereo._volume import gwc_volume_blocks

STRIP_PIXELS = 2**20  # fixed: full-resolution context stem work per stripe


# ------------------------------------------------------------------------------------------------ selective GRU
CTX_CH = 128  # context (inp) channels at every GRU level (hidden_dims = [128] * 3)


def split_selective_gru(g: torch.Tensor, ci: int) -> None:
    """Split a RaftConvGRU's convs: the context part (`ci` channels after the hidden state, constant over the
    iterations) becomes a conv of its own (`ctx_zr`, `ctx_q`, with the biases), the per-iteration convs see [h | rest]
    only (merged z|r weight). Done on the fp32 weights, before the fp16 cast."""
    Hd, k = g.convz.out_channels, g.convz.kernel_size[0]

    def keep(w: int) -> torch.Tensor:
        return torch.cat([w[:, :Hd], w[:, Hd + ci :]], 1)

    dev = g.convz.weight.device
    zr = nn.Conv2d(g.convz.in_channels - ci, 2 * Hd, k, padding=k // 2, bias=False).to(dev)
    zr.weight.data = keep(torch.cat([g.convz.weight.data, g.convr.weight.data], 0))
    q = nn.Conv2d(g.convq.in_channels - ci, Hd, k, padding=k // 2, bias=False).to(dev)
    q.weight.data = keep(g.convq.weight.data)
    czr = nn.Conv2d(ci, 2 * Hd, k, padding=k // 2, bias=True).to(dev)
    czr.weight.data = torch.cat([g.convz.weight.data, g.convr.weight.data], 0)[:, Hd : Hd + ci].clone()
    czr.bias = nn.Parameter(torch.cat([g.convz.bias.data, g.convr.bias.data]))
    cq = nn.Conv2d(ci, Hd, k, padding=k // 2, bias=True).to(dev)
    cq.weight.data = g.convq.weight.data[:, Hd : Hd + ci].clone()
    cq.bias = nn.Parameter(g.convq.bias.data.clone())
    g.convzr, g.convq_k, g.ctx_zr, g.ctx_q = zr, q, czr, cq
    g.fast = types.SimpleNamespace(convzr=zr, convq=q)
    del g.convz, g.convr, g.convq


def prepare_context(model: nn.Module, inp_list: list[torch.Tensor]) -> torch.Tensor:
    """Per level `[(czr, cq) of the small GRU, (czr, cq) of the large GRU]` from the (cam-weighted) context."""
    out = []
    for x, g in zip(
        inp_list, (model.update_block.gru04, model.update_block.gru08, model.update_block.gru16), strict=True
    ):
        out.append([(conv_ep(sub.ctx_zr, x), conv_ep(sub.ctx_q, x)) for sub in (g.small_gru, g.large_gru)])
    return out


def _gru_bufs(h: int, parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The [h | x] and [. | x] conv input buffers shared by the small and the large GRU (parts as in conv_gru_fast)."""
    b, Hd, hh, ww = h.shape
    k = cnn_kernels.kernels(h.device)
    widths = [p.shape[1] if isinstance(p, torch.Tensor) else p[1].shape[1] for p in parts]
    ctot = Hd + sum(widths)
    hx = torch.empty((b, ctot, hh, ww), device=h.device, dtype=h.dtype, memory_format=CL)
    rhx = torch.empty_like(hx)
    hx[:, :Hd].copy_(h)
    c0 = Hd
    for p, cw in zip(parts, widths, strict=True):
        if isinstance(p, torch.Tensor):
            hx[:, c0 : c0 + cw].copy_(p)
            rhx[:, c0 : c0 + cw].copy_(p)
        else:
            kind, src = p
            k.launch(
                kind + "_into2", *linear(hh * ww * cw // 8), src, cw, src.shape[2], src.shape[3],
                hx.data_ptr() + 2 * c0, rhx.data_ptr() + 2 * c0, ctot, hh, ww, cw,
            )  # fmt: skip
        c0 += cw
    return hx, rhx, ctot


def _gru_fused_step(
    gf: torch.Tensor, h: int, ctx: Sequence[Any], hx: torch.Tensor, rhx: torch.Tensor, ctot: int
) -> None:
    """One ConvGRU on the shared buffers: the z|r conv reads hx and writes z and r*h (into rhx[:, :Hd]); the q conv
    reads rhx and updates h in place (h must hold the previous state)."""
    czr, cq = ctx
    b, Hd, hh, ww = h.shape
    zr = torch.empty((b, 2 * Hd, hh, ww), device=h.device, dtype=h.dtype, memory_format=CL)
    e0 = ConvEpiArgs(0, 0, czr.data_ptr(), 2 * Hd, zr.data_ptr(), 2 * Hd, hx.data_ptr(), ctot, rhx.data_ptr())
    e1 = ConvEpiArgs(1, 0, cq.data_ptr(), Hd, zr.data_ptr(), 2 * Hd, h.data_ptr(), Hd)
    P = h.numel() // Hd
    if not (
        cutlass(0, hx, gf.convzr.weight, (hh, ww), e0) and cutlass(fused_cfg(P), rhx, gf.convq.weight, (hh, ww), e1)
    ):
        raise RuntimeError("cutlass_conv: GRU conv geometry not supported")


def _selective_gru(
    g: torch.Tensor, h: int, ctx: Sequence[Any], att: torch.Tensor, parts: list[torch.Tensor]
) -> torch.Tensor:
    """h <- att * small_gru(h) + (1 - att) * large_gru(h), in place. Batch 1: both GRUs share the [h | x] / [r*h | x]
    buffers (built once; the second z|r conv only overwrites the r*h slice)."""
    hs = h.clone()
    if h.shape[0] == 1 and h.shape[1] % 8 == 0:
        hx, rhx, ctot = _gru_bufs(h, parts)
        _gru_fused_step(g.small_gru.fast, hs, ctx[0], hx, rhx, ctot)
        _gru_fused_step(g.large_gru.fast, h, ctx[1], hx, rhx, ctot)
    else:
        conv_gru_fast(g.small_gru.fast, hs, ctx[0], parts)
        conv_gru_fast(g.large_gru.fast, h, ctx[1], parts)
    return h.lerp_(hs, att)


def update_block_fast(
    self: nn.Module,
    net: nn.Module,
    ctx: Sequence[Any],
    att: torch.Tensor,
    corr: torch.Tensor,
    disp: torch.Tensor,
    compute_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BasicSelectiveMultiUpdateBlock.forward for 3 GRU levels, inference (net updated in place; mask scaled 0.25)."""
    _selective_gru(self.gru16, net[2], ctx[2], att[2], [("pool2x", net[1])])
    _selective_gru(self.gru08, net[1], ctx[1], att[1], [("pool2x", net[0]), ("interp", net[2])])
    mf = motion_encoder_fast(self.encoder, disp, corr)
    _selective_gru(self.gru04, net[0], ctx[0], att[0], [mf, ("interp", net[1])])
    d = conv_ep(self.disp_head.conv1, net[0], act=ACT["relu"])
    delta = conv_ep(self.disp_head.conv2, d)
    mask = None
    if compute_mask:
        mask = conv_ep(self.mask_feat_4[0], net[0], act=ACT["relu"])
        mask = epilogue(mask, torch.full((mask.shape[1],), 0.25, device=mask.device), None, 0)
    return net, mask, delta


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
    net_list = [torch.tanh(x[0]).contiguous(memory_format=CL) for x in cnet_list]
    inp_list = [torch.relu(x[1]) for x in cnet_list]
    del cnet_list
    inp_list = [(self.cam(x) * x).contiguous(memory_format=CL) for x in inp_list]
    att = [self.sam(x) for x in inp_list]
    ctx = prepare_context(self, inp_list)
    del inp_list

    b, _, h, w = init_disp.shape
    disp = init_disp.float()
    disp_h = torch.empty((b, 1, h, w), device=disp.device, dtype=torch.float16, memory_format=CL)
    mask_feat_4 = None
    for itr in range(iters):
        geo_feat = geo_fn(disp)
        disp_h.copy_(disp)
        net_list, mask_feat_4, delta_disp = update_block_fast(
            self.update_block, net_list, ctx, att, geo_feat, disp_h, itr == iters - 1
        )
        disp = disp + delta_disp.float()

    xspx = self.spx_2_gru(mask_feat_4, stem_2x)
    return stereo_ops.convex_upsample(disp, self.spx_gru(xspx))


# ------------------------------------------------------------------------------------------------ prepare
def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval) for forward_kernels."""
    cnn_kernels.load(device)  # raises if a library or cuDNN is unusable: no silent fallback to PyTorch convs
    stereo_ops.load(device)
    model.eval()
    for g in (model.update_block.gru04, model.update_block.gru08, model.update_block.gru16):
        for sub in (g.small_gru, g.large_gru):
            split_selective_gru(sub, CTX_CH)
    patch_blocks(model, submodule, extractor, STRIP_PIXELS)
    cnn_kernels.patch_norms(model)  # remaining BatchNorms (incl. the backbone's BatchNormAct2d) and bare InstanceNorms
    cnn_kernels.prepare_convs(model)
    cnn_kernels.fuse_narrow(
        model.cnet
    )  # 64 / 96-channel context convs as CUTLASS narrow tiles (+ the ResidualBlock tail)
