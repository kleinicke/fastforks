"""Kernels inference path for IGEV-Stereo (general: any input size, no per-size compilation / tuning).

Port of our IGEV fork's `cuda-kernels` branch (core/inference.py, core/geometry.py `use_kernel`, igev_stereo.py
`forward_fast` kernel branch @ 25aeee1) in its only validated configuration: half=True, half_acc=True,
channels_last=True, kernels=True.

prepare_kernels(model, device), then forward_kernels(model, left, right, iters) (images [1, 3, H, W], 0..255, /32):
  - pure fp16 weights once; BatchNorm kept as an fp32 per-channel affine applied in the conv epilogue (folding it into
    the fp16 weights loses precision); NHWC / NDHWC throughout, layout-preserving norms
  - convs: fp16-accumulate cuDNN graphs (`cudnn_hacc`, also for ConvTranspose2d/3d as conv_dgrad); output channels
    zero-padded to a multiple of 8; bias / BN affine / residual / activation as one `igev` epilogue kernel
  - conv + epilogue as one CUTLASS kernel (`cutlass_conv`) for >= 128 output channels (64/96-channel convs are as
    fast or faster as cuDNN + a separate pass); a geometry the CUTLASS kernel does not support runs on cuDNN
  - ConvGRU without the 3 cats + 6 elementwise passes per level: merged z|r conv whose epilogue writes z and r*h into
    a second [r*h | x] buffer, the q conv updates h in place; pool / interp inputs written straight into the buffers
  - geometry-volume lookup as one kernel on the fp16 level-0 volumes (level 1 pooled on the fly): Midd-F geometry +
    correlation pyramids 2.9 GB -> 0.86 GB
  - context encoder full-resolution stage in row strips with a halo (exact; ~0.8 GB less at Midd-F)

The generic conv / norm machinery (the first three points) is `fastforks.shared.cnn_kernels`, the IGEV blocks (the
rest, shared with the IGEV-derived families) `fastforks.shared.cnn_kernels.igev`; this file holds the forward.
"""

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.kernels import stereo_ops
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import CL
from fastforks.shared.cnn_kernels.igev import (
    GeoLookup,
    merge_gru_zr,
    patch_blocks,
    prepare_context,
    update_block_fast,
)
from fastforks.shared.igev_blocks.net import extractor, submodule
from fastforks.shared.igev_blocks.net.submodule import disparity_regression
from fastforks.stereo._volume import gwc_volume_blocks

STRIP_PIXELS = 2**20  # fixed: full-resolution context stem work per stripe


# ------------------------------------------------------------------------------------------------ forward
@torch.no_grad()
def forward_kernels(self: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32) -> torch.Tensor:
    """IGEVStereo.forward_fast with the kernels (cuda-kernels branch): fp16 NHWC, disparity state + lookup coordinates
    + softmax / regression / upsampling in fp32, no host syncs in the loop, upsampling features only after the last
    iteration, encoder temporaries freed before the next stage."""
    D = self.args.max_disp // 4
    im1 = (2 * (image1 / 255.0) - 1.0).half().contiguous(memory_format=CL)
    im2 = (2 * (image2 / 255.0) - 1.0).half().contiguous(memory_format=CL)

    # right view first: only its 1/4 matching features are kept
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
    net_list = [torch.tanh(x[0]) for x in cnet_list]
    inp_list = [torch.relu(x[1]) for x in cnet_list]
    del cnet_list
    ctx = prepare_context(self, inp_list)

    b, _, h, w = init_disp.shape
    disp = init_disp.float()
    disp_h = torch.empty((b, 1, h, w), device=disp.device, dtype=torch.float16, memory_format=CL)
    mask_feat_4 = None
    for itr in range(iters):
        geo_feat = geo_fn(disp)
        disp_h.copy_(disp)
        net_list, mask_feat_4, delta_disp = update_block_fast(
            self.update_block, net_list, ctx, geo_feat, disp_h, itr == iters - 1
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
    ub = model.update_block
    merge_gru_zr(ub.gru04, ub.gru08, ub.gru16)  # merged z|r convs (biases: context, see prepare_context)
    patch_blocks(model, submodule, extractor, STRIP_PIXELS)
    cnn_kernels.patch_norms(model)  # remaining BatchNorms (incl. the backbone's BatchNormAct2d) and bare InstanceNorms
    cnn_kernels.prepare_convs(model)
    cnn_kernels.fuse_narrow(
        model.cnet
    )  # 64 / 96-channel context convs as CUTLASS narrow tiles (+ the ResidualBlock tail)
