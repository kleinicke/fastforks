"""GeoCalib's network on our kernels: its levels joined once for both heads, their activations and sums in the convs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import RELU, epilogue
from fastforks.kernels.cudnn_hacc import module_conv, route_convs
from fastforks.shared.mscan import MSCAN
from fastforks.shared.mscan.kernels import prepare

from .net import modules as gm

if TYPE_CHECKING:
    from .net.geocalib import GeoCalib


def fuse(net: GeoCalib, device: torch.device) -> None:
    """Run the fp16 network on our kernels."""
    prepare(net.backbone, device)
    route_convs([*net.ll_enc.modules(), *net.perspective_decoder.modules()])
    override(net.backbone, _encoder)
    for m in net.modules():
        if isinstance(m, gm.ConvModule):
            override(m, _conv_relu)
        elif isinstance(m, gm.LightHamHead):
            override(m, _head)


def _encoder(self: MSCAN, x: torch.Tensor) -> torch.Tensor:
    """The four stage outputs, resized to the first one's size and joined: both heads start with that."""
    first, *maps = MSCAN.forward(self, x)
    maps = [F.interpolate(m, first.shape[2:], mode="bilinear", align_corners=False) for m in maps]
    return torch.cat([first, *maps], 1)


def _conv_relu(self: gm.ConvModule, x: torch.Tensor) -> torch.Tensor:
    return module_conv(self.conv, x, act=RELU)


def _head(self: gm.LightHamHead, features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`LightHamHead.forward`; "hl": the joined maps. Its inputs to the residual units are >= 0."""
    x, low = self.squeeze(features["hl"]), features["ll"]
    ham = self.hamburger
    x = module_conv(ham.ham_out.conv, ham.factorise(ham.ham_in(x)), res=x, act=RELU, after=True)
    x = F.interpolate(self.align(x), scale_factor=2, mode="bilinear", align_corners=False)
    x = F.interpolate(self.out_conv(x), scale_factor=2, mode="bilinear", align_corners=False)
    first, second = self.ll_fusion.resConfUnit1, self.ll_fusion.resConfUnit2
    x = epilogue(x, res=module_conv(first.conv2, module_conv(first.conv1, low, act=RELU), res=low), act=RELU)
    x = module_conv(second.conv2, module_conv(second.conv1, x, act=RELU), res=x)
    return x, self.linear_pred_uncertainty(x).squeeze(1)
