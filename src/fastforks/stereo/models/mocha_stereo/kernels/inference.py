"""Kernels inference path for MoCha-Stereo (general: any input size, no per-size compilation / tuning).

The portable forward (`net/inference.py`) on the shared kernel libraries, after our MoCha fork's `cuda-kernels` tier:

prepare_kernels(model, device), then forward_kernels(model, left, right, iters) (images [1, 3, H, W], 0..255, /32):
  - pure fp16 weights once; BatchNorm kept as an fp32 per-channel affine in the conv epilogue; NHWC / NDHWC
  - convs: conv, bias / BN affine, residual and activation in one kernel (`fastforks.shared.cnn_kernels`)
  - LSTM: the [h | x] gate-conv input assembled in one buffer (`igev` pool2x_into / interp_into), one merged 4-gate
    conv per level, then the `mocha` lstm_gates kernel (context + gate biases, sigmoid / tanh, state update in place);
    Mogrifier gates as conv + sigmoid epilogue
  - BatchNormAct2d SiLU (EfficientNet backbone) and feature.BasicConv ReLU in the BN / conv epilogue
  - geometry / correlation lookup as one kernel (`igev` geo_lookup) on the fp16 level-0 volumes
"""

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type
from fastforks.kernels import mocha as mocha_kernels
from fastforks.kernels import stereo_ops
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep
from fastforks.shared.cnn_kernels.igev import (
    GeoLookup,
    disp_head,
    gru_inputs,
    motion_fill,
    patch_blocks,
    prepare_basic_conv,
    update_grus,
)

from ..net import extractor, feature, submodule
from ..net.inference import mccv, remp
from ..net.mccv import Mca_Camp
from ..net.submodule import build_gwc_volume_fast, disparity_regression
from ..net.update import pool2x

SIG = ACT["sigmoid"]
STRIP_PIXELS = 2**20  # fixed: full-resolution context stem work per stripe


def _lstm(g: nn.Module, h: torch.Tensor, ctx: torch.Tensor, parts: Sequence[Any]) -> torch.Tensor:
    """update.LSTM(c=h, h, *ctx, x) in place on h: Mogrifier (lstm16), merged 4-gate conv, `mocha` lstm_gates kernel
    (ctx: context + gate biases; cell input = previous h, as upstream's aliased netC / netH lists)."""
    b, hd, hh, ww = h.shape
    hin = h
    if len(parts) == 1 and parts[0][1].shape[1] == hd:  # Mogrifier: x = 2 sigmoid(Q h) x, h = 2 sigmoid(R x) h
        x = pool2x(parts[0][1]).contiguous(memory_format=CL)
        hin = h.clone()
        for ind in range(g.m.iters):
            if ind % 2 == 0:
                x.mul_(conv_ep(g.m.Q, hin, act=SIG)).mul_(2)
            else:
                hin.mul_(conv_ep(g.m.R, x, act=SIG)).mul_(2)
        parts = [x]
    gates = conv_ep(g.conv4, gru_inputs(hin, parts, copies=1)[0])
    mocha_kernels.load(h.device).launch(
        "lstm_gates", *linear(b * hh * ww * hd), gates, ctx, None, h, hd, b * hh * ww, hd
    )
    return h


@torch.no_grad()
def forward_kernels(self: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32) -> torch.Tensor:
    """forward_fast (net/inference.py) on the kernels; returns the disparity [B, 1, H, W] fp32."""
    D = self.args.max_disp // 4
    im1 = 2 * (image1 / 255.0) - 1.0
    im2 = 2 * (image2 / 255.0) - 1.0
    i1, i2 = (x.half().contiguous(memory_format=CL) for x in (im1, im2))

    fr = self.feature(i2)  # right view: 1/4 matching features, 1/8 and 1/16 for the MCCV
    fr0 = torch.cat((fr[0], self.stem_4(self.stem_2(i2))), 1)
    match_right = self.desc(self.conv(fr0))
    del fr0, i2
    fl = self.feature(i1)
    stem_2x = self.stem_2(i1)
    stem_4x = self.stem_4(stem_2x)
    fl[0] = torch.cat((fl[0], stem_4x), 1)
    del stem_4x
    match_left = self.desc(self.conv(fl[0]))

    gwc_volume = build_gwc_volume_fast(match_left, match_right, D, 8, True)
    gwc_volume = self.corr_stem(gwc_volume)
    gwc_volume = self.corr_feature_att(gwc_volume, fl[0])
    ccv = mccv(self.mccv, fl, fr, CL) if isinstance(self.mccv, Mca_Camp) else self.mccv(fl, fr)
    del fr, fl
    volume = self.cost_agg(gwc_volume, ccv)
    del gwc_volume, ccv
    prob = F.softmax(self.classifier(volume).squeeze(1).float(), dim=1)
    init_disp = disparity_regression(prob, D)
    del prob
    geo_fn = GeoLookup(match_left, match_right, volume, self.args.corr_radius)
    del volume, match_left, match_right

    cnet_list = self.cnet(i1, num_layers=self.args.n_gru_layers)
    del i1
    net = [torch.tanh(x[0]).contiguous(memory_format=CL) for x in cnet_list]  # hidden states, updated in place
    ub = self.update_block
    lstms = (ub.lstm04, ub.lstm08, ub.lstm16)
    ctx = [
        conv_ep(conv, torch.relu(x[1]), None, g._tc)
        for x, conv, g in zip(cnet_list, self.context_zqr_convs, lstms, strict=True)
    ]
    del cnet_list

    disp = init_disp.float()
    for _ in range(iters):
        update_grus(lstms, net, ctx, [motion_fill(ub.encoder, disp.half(), geo_fn(disp))], _lstm)
        disp = disp + disp_head(ub.disp_head, net[0]).float()

    xspx = self.spx_2_gru(ub.mask_feat_4(net[0]), stem_2x)
    disp_up = stereo_ops.convex_upsample(disp, self.spx_gru(xspx))
    return disp_up + remp(self.REMP, disp_up, im1, im2, torch.float16, CL)


@torch.no_grad()
def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (fp32, on `device`, eval) for forward_kernels."""
    cnn_kernels.load(device)  # raises if a library is unusable: no silent fallback to PyTorch convs
    stereo_ops.load(device)
    mocha_kernels.load(device)
    model.eval()
    for g, conv in zip(
        (model.update_block.lstm04, model.update_block.lstm08, model.update_block.lstm16),
        model.context_zqr_convs,
        strict=True,
    ):
        convs = (g.conv_it, g.conv_ft, g.conv_c_t, g.conv_ot)
        c4 = nn.Conv2d(g.conv_it.in_channels, 4 * g.conv_it.out_channels, 3, padding=1, bias=False)
        c4.weight.data = torch.cat([c.weight.data for c in convs], 0)
        g.conv4 = c4.to(g.conv_it.weight.device)
        g._tc = (conv.bias.float() + torch.cat([c.bias.float() for c in convs])).contiguous()  # context + gate biases
    patch_blocks(model, submodule, extractor, STRIP_PIXELS)
    for m in model.modules():
        if base_type(m) is feature.BasicConv and isinstance(m.conv, (nn.Conv2d, nn.ConvTranspose2d)):
            prepare_basic_conv(m, ACT["relu"])
    cnn_kernels.patch_norms(model)  # remaining BatchNorms (incl. the backbone's BatchNormAct2d) and bare InstanceNorms
    cnn_kernels.prepare_convs(model)
