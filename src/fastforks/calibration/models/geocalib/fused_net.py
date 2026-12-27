"""GeoCalib's network on our kernels: its levels joined once for both heads, their activations and sums in the convs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import RELU, epilogue
from fastforks.kernels import nmf
from fastforks.kernels.cudnn_hacc import conv_half_acc, module_conv, route_convs
from fastforks.shared.mscan import MSCAN, NMF_STEPS
from fastforks.shared.mscan.kernels import prepare

from .net import modules as gm

if TYPE_CHECKING:
    from .net.geocalib import GeoCalib


def fuse(net: GeoCalib, device: torch.device) -> None:
    """Run the fp16 network on our kernels."""
    nmf.load(device)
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


def _hamburger(self: gm.Hamburger, x: torch.Tensor) -> torch.Tensor:
    """`Hamburger.forward`: `ham_out`'s weights times the bases first, a conv of the 64 coefficients then."""
    out, conv = torch.empty_like(x), self.ham_out.conv
    for y, res, to in zip(self.ham_in(x).split(1), x.split(1), out.split(1), strict=True):
        coef, bases = nmf.factorise(y[0].flatten(1).T, self.bases[0], NMF_STEPS)
        weight = (conv.weight.flatten(1) @ bases.T)[:, :, None, None]
        coef = coef.view(1, *y.shape[2:], -1).permute(0, 3, 1, 2)
        conv_half_acc(coef, weight, conv.bias, (0, 0), (1, 1), res=res, act=RELU, after=True, out=to)
    return out


def _head(self: gm.LightHamHead, features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`LightHamHead.forward`; "hl": the joined maps. Its inputs to the residual units are >= 0."""
    x, low = self.squeeze(features["hl"]), features["ll"]
    x = _hamburger(self.hamburger, x)
    x = F.interpolate(self.align(x), scale_factor=2, mode="bilinear", align_corners=False)
    x = F.interpolate(self.out_conv(x), scale_factor=2, mode="bilinear", align_corners=False)
    first, second = self.ll_fusion.resConfUnit1, self.ll_fusion.resConfUnit2
    x = epilogue(x, res=module_conv(first.conv2, module_conv(first.conv1, low, act=RELU), res=low), act=RELU)
    x = module_conv(second.conv2, module_conv(second.conv1, x, act=RELU), res=x)
    return x, self.linear_pred_uncertainty(x).squeeze(1)
