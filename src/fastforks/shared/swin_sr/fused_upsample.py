"""The upsamplers without layout copies and extra passes, for the kernels runners.

torch runs `PixelShuffle` on a channels-last map as a permuting copy, and the next convolution copies back to
channels-last. `fuse_pixelshuffle(net)` does both in one pass (`dat_interaction.pixel_shuffle`). `fuse_nearest(net)`
makes each nearest 2x, convolution and leaky ReLU of the real-world models' head one transposed convolution.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import torch
from torch import nn

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import LEAKY, Deconv
from fastforks.kernels import cudnn_hacc, dat_interaction
from fastforks.shared.up_deconv import up_deconv_weight


def _shuffle(shuffle: nn.PixelShuffle, x: torch.Tensor) -> torch.Tensor:
    return dat_interaction.pixel_shuffle(x, shuffle.upscale_factor)


def fuse_pixelshuffle(net: nn.Module) -> None:
    """Replace the shuffles behind a `Conv2d` in `net`'s `nn.Sequential`s that the kernel covers (scale 2 / 3, 8n maps).

    The shuffle does not go into the convolution: the convolution's input is freed before the shuffled map is allocated
    (swin2sr-x4 at 512 x 512: 107 MB of the peak).
    """
    for m in net.modules():
        for conv, shuffle in pairwise(m.children() if isinstance(m, nn.Sequential) else ()):
            if (
                isinstance(conv, nn.Conv2d)
                and isinstance(shuffle, nn.PixelShuffle)
                and shuffle.upscale_factor in {2, 3}
                and conv.out_channels % (8 * shuffle.upscale_factor**2) == 0
            ):
                dat_interaction.load(conv.weight.device)
                override(shuffle, _shuffle)


def _nearest(net: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - SwinIR or Swin2SR
    for up, bias in net.__dict__["_ups"]:
        x = up(x, bias, act=LEAKY)
    return net.conv_last(cudnn_hacc.module_conv(net.conv_hr, x, act=LEAKY))


def fuse_nearest(net: Any, name: str) -> None:  # noqa: ANN401
    """Replace the method `name` of a fp16 SwinIR or Swin2SR, its `nearest+conv` head."""
    ups = (net.get_submodule(n) for n in ("conv_up1", "conv_up2") if hasattr(net, n))
    net.__dict__["_ups"] = [(Deconv(up_deconv_weight(c.weight.detach()), (1, 1), (2, 2)), c.bias) for c in ups]
    override(net, _nearest, name)
