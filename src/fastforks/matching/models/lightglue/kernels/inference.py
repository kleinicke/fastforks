"""Kernels path of DISK's U-Net (the LightGlue DISK variant): fp16 NHWC convolutions through `cnn_kernels.conv_ep`.

The U-Net is 16 convolutions (5 x 5, up to 129 output channels) with InstanceNorm + PReLU in front of each, 70 % of
the DISK extractor's time in fp32 (TF32 implicit GEMM). Here the weights are fp16 NHWC, every convolution is a
fp16-accumulate cuDNN graph (CUTLASS for >= 128 output channels) with the bias in the epilogue, and InstanceNorm
(fp32 statistics) and the PReLU are one in-place pass over the map (`norm_act`); each up block writes the x2
upsampling next to its skip channels (`resize_cat`). The first convolution (3 input channels) gets its input padded
to 8 channels. The last convolution (128 descriptor + 1 heatmap channels) runs as a 128-channel CUTLASS conv and an
8-channel (padded) CUTLASS conv into one buffer. A single 136-channel conv computes 256 channels in 128-wide tiles.
The narrow CUTLASS tile keeps the same accumulation order for the heatmap. Detection (NMS, top-k) and the
descriptor lookup stay float32, as in portable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override
from fastforks.kernels import norm_act, resize_cat
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import CL, conv_ep

if TYPE_CHECKING:
    from ..net.disk import DISK, Conv, ThinUnetUpBlock, Unet

_IN_PAD = 8  # input channels of the first convolution after padding
_DESC = 128  # descriptor channels of the last convolution (its heatmap channel follows)


class _SplitConv(nn.Module):
    """The last convolution as its descriptor and heatmap parts, both written into one channels-last buffer."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        w, b = conv.weight.data, conv.bias.data if conv.bias is not None else None
        self.full = conv
        self.out_channels = conv.out_channels
        self.desc, self.heat = (
            nn.Conv2d(conv.in_channels, n, conv.kernel_size, padding=conv.padding, bias=b is not None, device="meta")
            for n in (_DESC, conv.out_channels - _DESC)
        )
        for part, rows in ((self.desc, slice(0, _DESC)), (self.heat, slice(_DESC, None))):
            part.weight = nn.Parameter(w[rows], requires_grad=False)
            if b is not None:
                part.bias = nn.Parameter(b[rows], requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[1, out_channels, H, W]` (a view of the padded buffer) of a channels-last fp16 `x`."""
        # Small maps use a different reduction tile (K=64) that has no narrow counterpart.
        if cnn_kernels.fused_cfg(x.shape[2] * x.shape[3]) != 0:
            return conv_ep(self.full, x)
        k = self.heat.weight.shape[0]  # padded by prepare_convs
        dest = torch.empty((1, _DESC + k, *x.shape[2:]), device=x.device, dtype=torch.float16, memory_format=CL)
        cnn_kernels.conv_ep_into(self.desc, x, dest, 0)
        cnn_kernels.conv_ep_into(self.heat, x, dest, _DESC)
        return dest[:, : self.out_channels]


def _conv_forward(self: Conv, x: torch.Tensor) -> torch.Tensor:
    """`conv(prelu(instance_norm(x)))` (norm and gate skipped in the first block) of a channels-last fp16 `x`."""
    norm, nonl, _, conv = self
    if isinstance(norm, nn.InstanceNorm2d):
        rstd, shift = cnn_kernels.instance_affine(x, norm.eps)
        slopes = nonl.weight.float()  # what torch's fp16 prelu multiplies by
        if not norm_act.instance_norm_prelu_(x, rstd.view(-1).contiguous(), shift.view(-1).contiguous(), slopes):
            x = F.prelu(cnn_kernels.instance_norm(x, norm.eps), nonl.weight)  # older builds
    return conv(x) if isinstance(conv, _SplitConv) else conv_ep(conv, x)


def _up_forward(self: ThinUnetUpBlock, bot: torch.Tensor, hor: torch.Tensor) -> torch.Tensor:
    """`conv(cat(upsample_x2(bot), hor))` with the upsampling written next to the skip channels (`resize_cat`).

    torch's channels-last bilinear upsampling and the concatenation are two passes over the decoder's largest maps.
    """
    if hor.shape[-2:] != (2 * bot.shape[-2], 2 * bot.shape[-1]):  # the x2 scale factor: the sizes, as in `cat`
        msg = f"DISK up block: skip {tuple(hor.shape)} is not twice the size of {tuple(bot.shape)}"
        raise ValueError(msg)
    return self.conv(resize_cat.resize_cat(bot, hor))


def prepare_disk(disk: DISK, device: torch.device) -> None:
    """Switch the U-Net of `disk` (fp32, eval, on `device`) to the kernels path in place.

    Raises:
        KernelUnavailableError: A kernel library is unusable on `device`.
    """
    cnn_kernels.load(device)
    unet: Unet = disk.unet
    first = unet.path_down[0][1][3]
    for m in unet.modules():
        if isinstance(m, nn.Conv2d):
            m.padding = (m.kernel_size[0] // 2, m.kernel_size[1] // 2)  # padding="same" (odd kernels)
    w = first.weight.data
    first.weight.data = torch.cat([w, w.new_zeros(w.shape[0], _IN_PAD - w.shape[1], *w.shape[2:])], 1)
    first.in_channels = _IN_PAD
    last: Conv = unet.path_up[-1].conv
    if last[3].out_channels > _DESC:  # descriptors + heatmap
        last[3] = _SplitConv(last[3])
    cnn_kernels.prepare_convs(unet)
    if isinstance(last[3], _SplitConv):
        # A cuDNN plan for just the heatmap changes near-tied NMS peaks and hence the selected matches.
        cnn_kernels.fuse_narrow(last[3].heat, min_channels=8)
    for m in unet.modules():
        if type(m).__name__ == "Conv":  # the U-Net block: norm, gate, dropout, conv
            override(m, _conv_forward)
        elif type(m).__name__ == "ThinUnetUpBlock":
            override(m, _up_forward)
    disk.unet = KernelUnet(unet)


class KernelUnet(nn.Module):
    """The prepared U-Net on a float32 NCHW image: fp16 channels-last inside, fp16 NHWC output."""

    def __init__(self, unet: Unet) -> None:
        """Wrap the prepared `unet`."""
        super().__init__()
        self.unet = unet

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """The heatmap and descriptor channels of the U-Net (`Unet.forward` without its channel check)."""
        x = F.pad(images.half(), (0, 0, 0, 0, 0, _IN_PAD - images.shape[1])).contiguous(memory_format=CL)
        features = [x]
        for layer in self.unet.path_down:
            features.append(layer(features[-1]))
        bot = features[-1]
        for layer, hor in zip(self.unet.path_up, features[-2::-1]):
            bot = layer(bot, hor)
        return bot
