"""GeoCalib's network on our kernels: its levels joined once for both heads, their activations and sums in the convs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import RELU, epilogue
from fastforks.kernels.cudnn_hacc import module_conv, route_convs

from .net import modules as gm

if TYPE_CHECKING:
    from .net.geocalib import GeoCalib


def fuse(net: GeoCalib) -> None:
    """Run the fp16 network on our kernels."""
    route_convs(net.modules())
    override(net.backbone, _encoder)
    for m in net.modules():
        if isinstance(m, gm.ConvModule):
            override(m, _conv_relu)
        elif isinstance(m, gm.NMF2D):
            override(m, _nmf)
        elif isinstance(m, gm.LightHamHead):
            override(m, _head)


def _encoder(self: gm.MSCAN, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The four stage outputs, resized to the first one's size and joined: both heads start with that."""
    x = data["image"].flip(1) * 255.0
    maps: list[torch.Tensor] = []
    for i in range(1, self.num_stages + 1):
        x, h, w = getattr(self, f"patch_embed{i}")(x)
        for block in getattr(self, f"block{i}"):
            x = block(x, h, w)
        x = getattr(self, f"norm{i}")(x).unflatten(1, (h, w)).permute(0, 3, 1, 2)
        maps.append(x if i == 1 else F.interpolate(x, maps[0].shape[2:], mode="bilinear", align_corners=False))
    return {"features": torch.cat(maps, 1)}


def _conv_relu(self: gm.ConvModule, x: torch.Tensor) -> torch.Tensor:
    return module_conv(self.conv, x, act=RELU)


def _nmf(self: gm.NMF2D, x: torch.Tensor) -> torch.Tensor:
    """`NMF2D.forward` in float32 from and to channels-last maps."""
    b, c, h, w = x.shape
    x = x.float().permute(0, 2, 3, 1).reshape(b, h * w, c).transpose(1, 2)
    bases, coef = self.local_inference(x, self._build_bases(b, 1, c, self.R))
    y = self.compute_coef(x, bases, coef) @ bases.transpose(1, 2)
    return y.half().view(b, h, w, c).permute(0, 3, 1, 2)


def _head(self: gm.LightHamHead, features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`LightHamHead.forward`; "hl": the joined maps. Its inputs to the residual units are >= 0."""
    x, low = self.squeeze(features["hl"]), features["ll"]
    ham = self.hamburger
    x = module_conv(ham.ham_out.conv, ham.ham(ham.ham_in(x)), res=x, act=RELU, after=True)
    x = F.interpolate(self.align(x), scale_factor=2, mode="bilinear", align_corners=False)
    x = F.interpolate(self.out_conv(x), scale_factor=2, mode="bilinear", align_corners=False)
    first, second = self.ll_fusion.resConfUnit1, self.ll_fusion.resConfUnit2
    x = epilogue(x, res=module_conv(first.conv2, module_conv(first.conv1, low, act=RELU), res=low), act=RELU)
    x = module_conv(second.conv2, module_conv(second.conv1, x, act=RELU), res=x)
    return x, self.linear_pred_uncertainty(x).squeeze(1)
