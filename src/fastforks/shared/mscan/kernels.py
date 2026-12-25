"""A folded MSCAN on CUDA kernels: its depthwise convs as direct NHWC kernels, GELUs and residuals inside the convs."""

from __future__ import annotations

from typing import Any

import torch

from fastforks._core.patch import override
from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv
from fastforks.kernels.cudnn_hacc import module_conv, route_convs

from . import MSCAN, Mlp, MSCAAttention, MSCASpatialAttention

_Mod = Any  # modules with the derived buffers `_dw` / `_bias32` (set by `prepare`)


def _dw(conv: _Mod, x: torch.Tensor, *, act: int = 0) -> torch.Tensor:
    """`act(dwconv(x))`, bias included, as one kernel (fp16 NHWC, fp32 accumulation)."""
    return conv_ops.dwconv(x, conv._dw, None, (1, 1), conv.padding, act, shift=conv._bias32)  # noqa: SLF001


def _attention(self: MSCAAttention, x: torch.Tensor) -> torch.Tensor:
    a = _dw(self.conv0, x)
    a0 = _dw(self.conv0_2, _dw(self.conv0_1, a))
    a1 = _dw(self.conv1_2, _dw(self.conv1_1, a))
    a2 = _dw(self.conv2_2, _dw(self.conv2_1, a))
    return self.conv3(a.add_(a0).add_(a1).add_(a2)) * x


def _spatial(self: MSCASpatialAttention, x: torch.Tensor) -> torch.Tensor:
    y = self.spatial_gating_unit(module_conv(self.proj_1, x, act=conv_ops.GELU))
    if self.res_scale is None:
        return module_conv(self.proj_2, y, res=x)
    return torch.addcmul(self.proj_2(y), x, self.res_scale)


def _mlp(self: Mlp, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(_dw(self.dwconv, self.fc1(x), act=conv_ops.GELU))


def prepare(net: MSCAN, device: torch.device) -> None:
    """Route the depthwise convs of the fp16 `net` through `fvm_conv` and all others through `cudnn_hacc`.

    Raises:
        KernelUnavailableError: A library has no binary for this GPU / driver.
    """
    fvm_conv.load(device)
    route_convs(net.modules())
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d) and m.groups == m.in_channels and m.in_channels % 8 == 0:
            conv: _Mod = m
            conv._dw = conv_ops.rsc(m.weight)  # noqa: SLF001
            conv._bias32 = None if m.bias is None else m.bias.detach().float().contiguous()  # noqa: SLF001
        if isinstance(m, MSCAAttention):
            override(m, _attention)
        elif isinstance(m, MSCASpatialAttention):
            override(m, _spatial)
        elif isinstance(m, Mlp):
            override(m, _mlp)
