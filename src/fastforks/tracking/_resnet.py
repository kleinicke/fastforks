"""The ResNets of the trackers on the fused conv, channels-last fp16 (kernels mode).

`block` is a pre-activation block of TAPIR and LocoTrack, `stages` the encoder of CoTracker and AllTracker's tiny model.
Exact sums: tracks are matches of these features, their errors against float32 grow by half with the fast ones.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks.kernels import torch_resize
from fastforks.kernels.cudnn_hacc import conv_half_acc
from fastforks.kernels.locotrack_sample import instance_norm_relu
from fastforks.shared.instance_norm import RELU, instance_norm, resblock_forward

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


def same_conv(conv: nn.Conv2d, x: torch.Tensor, *, res: torch.Tensor | None = None) -> torch.Tensor:
    """`conv(x) (+ res)` with SAME padding (JAX): the conv's own symmetric halo, an odd pixel added at the end."""
    pads = [max(k - (n - 1) % s - 1, 0) for n, k, s in zip(x.shape[2:], conv.kernel_size, conv.stride, strict=True)]
    if any(p % 2 for p in pads):
        x = F.pad(x, (0, pads[1] % 2, 0, pads[0] % 2))
    return conv_half_acc(x.half(), conv.weight, conv.bias, [p // 2 for p in pads], conv.stride, res=res, exact=True)


def _norm_relu(norm: nn.InstanceNorm2d, x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """`relu(norm(x))`; `F.instance_norm` would copy a channels-last map to NCHW and back."""
    weight, bias = cast("torch.Tensor", norm.weight), cast("torch.Tensor", norm.bias)
    return instance_norm_relu(x, weight, bias, norm.eps, inplace=inplace)


def block(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `BlockV2`
    """`BlockV2.forward` (the shortcut and the group outputs are never overwritten)."""
    shortcut = x
    x = _norm_relu(m.bn_0, x)
    if m.proj_conv is not None:
        shortcut = same_conv(m.proj_conv, x)
    return same_conv(m.conv_1, _norm_relu(m.bn_1, same_conv(m.conv_0, x), inplace=True), res=shortcut)


def stages(enc: Any, stride: int) -> Callable[[torch.Tensor], torch.Tensor]:  # noqa: ANN401 - a `BasicEncoder`
    """The forward of a RAFT-style encoder that joins its four stages, resized to `1 / stride`; its convs are routed.

    ReLUs and sums run in the norms' passes, the resizes in place.
    """
    enc = weakref.proxy(enc)  # the caller keeps the result on `enc`: no reference cycle
    layers = (enc.layer1, enc.layer2, enc.layer3, enc.layer4)
    wide = [layer[-1].conv2.out_channels for layer in layers]

    def forward(x: torch.Tensor) -> torch.Tensor:
        n, _, h, w = x.shape
        x = instance_norm(enc.norm1, enc.conv1(x), RELU, inplace=True)
        size, cl = (n, sum(wide), h // stride, w // stride), torch.channels_last
        maps, at = None, 0
        for layer, c in zip(layers, wide, strict=True):
            for block in layer:
                x = resblock_forward(block, x)
            if maps is None:  # not before: the first layer needs the most memory
                maps = torch.empty(size, dtype=x.dtype, device=x.device, memory_format=cl)
            torch_resize.resize_into(maps[:, at : at + c], x, align_corners=True)
            at += c
        return enc.conv3(instance_norm(enc.norm2, enc.conv2(maps), RELU, inplace=True))

    return forward
