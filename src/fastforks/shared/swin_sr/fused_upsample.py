"""The pixel-shuffle upsampler's bias adds and shuffles in one pass, for the kernels runners.

torch runs `Conv2d, PixelShuffle` on a channels-last map as the convolution, a bias add, the shuffle's permuting copy
and the next convolution's copy back to channels-last. `fuse_pixelshuffle(net)` leaves the bias to the shuffle's kernel
(`dat_interaction.pixel_shuffle`, channels-last in and out): one pass over the upsampled map instead of three
(results/2026-12-22_pixel_shuffle.md).
"""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

from torch import nn

from fastforks._core.patch import override
from fastforks.kernels import dat_interaction

if TYPE_CHECKING:
    import torch


def _biased_shuffle(shuffle: nn.PixelShuffle, x: torch.Tensor) -> torch.Tensor:
    """`PixelShuffle(x + bias)`, the bias taken over from the convolution before it."""
    return dat_interaction.pixel_shuffle(x, shuffle.upscale_factor, shuffle.bias)  # ty: ignore[invalid-argument-type]


def fuse_pixelshuffle(net: nn.Module) -> None:
    """Fuse the `Conv2d, PixelShuffle` pairs of `net`'s `nn.Sequential`s that the kernel covers (scale 2 / 3, 8n maps).

    The bias moves to the shuffle, not the shuffle into the convolution: the convolution's input is then freed before
    the shuffled map is allocated (swin2sr-x4 at 512 x 512: 107 MB of the peak).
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
                shuffle.register_parameter("bias", conv.bias)  # ty: ignore[invalid-argument-type]
                conv.bias = None
                override(shuffle, _biased_shuffle)
