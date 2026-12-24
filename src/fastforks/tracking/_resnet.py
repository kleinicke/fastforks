"""The pre-activation ResNet of TAPIR and LocoTrack on the fused conv, channels-last fp16 (kernels mode).

Exact sums: tracks are matches of these features, their errors against float32 grow by half with the fast ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks.kernels.cudnn_hacc import conv_half_acc
from fastforks.kernels.locotrack_sample import instance_norm_relu

if TYPE_CHECKING:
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
