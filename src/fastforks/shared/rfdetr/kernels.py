"""Packed-QKV flash attention and fused GEMMs for RF-DETR's windowed DINOv2 backbone, fused convs behind it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, dwconv, linear, rsc
from fastforks.kernels import cudnn_hacc
from fastforks.kernels.flash_hacc import Flash64
from fastforks.shared.deform_attn import sampled, use_fast_sampling

from .net import ConvX, proposals

if TYPE_CHECKING:
    from .net import RFDETR

HEAD_DIM = 64  # fixed: the flash kernel's head dimension


def _attention(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a packed `SelfAttention`
    """One packed projection and flash attention that accumulates in float32."""
    b, n, c = x.shape
    qkv = linear(x, self.qkv.weight, self.qkv.bias).view(b, n, 3, -1, HEAD_DIM)
    return self.flash(*qkv.unbind(2), HEAD_DIM**-0.5).reshape(b, n, c)


def _block(self: Any, x: torch.Tensor, windows: int) -> torch.Tensor:  # noqa: ANN401 - a `Block`
    """The block with the residuals and GELU in the GEMMs, whose weights hold the LayerScale."""
    b, n, c = x.shape
    out, fc1, fc2 = self.attention.output.dense, self.mlp.fc1, self.mlp.fc2
    y = self.attention.attention(self.norm1(x).view(b // windows, windows * n, c)).view(b, n, c)
    x = linear(y, out.weight, out.bias, res=x)
    y = linear(self.norm2(x), fc1.weight, fc1.bias, act=GELU)
    return linear(y, fc2.weight, fc2.bias, res=x)


def _depthwise_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `DepthwiseBlock`
    """The block in channels-last memory: fvm_conv depthwise, no layout copies around the norm."""
    y = dwconv(x, self.w_rsc, self.dwconv.bias, [1, 1], [1, 1], 0).permute(0, 2, 3, 1)
    return linear(self.norm(y), self.pwconv1.weight, self.pwconv1.bias, act=GELU).permute(0, 3, 1, 2) + x


def wide_fc2(self: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """A linear layer whose output stays float32 until after its bias."""
    y = torch.addmm(self.bias, x.reshape(-1, x.shape[-1]), self.weight.t(), out_dtype=torch.float32)
    return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)


def use_kernels(net: RFDETR) -> None:
    """Run the loaded float16 `net` on the kernels, ready for a CUDA graph; the Seg head returns the masks' factors."""
    backbone: Any = net.backbone[0]
    for block in backbone.encoder.encoder.encoder.layer:
        attention = block.attention.attention
        attention.pack()
        attention.flash = Flash64(fp16_scores=False)
        override(attention, _attention)
        for layer, scale in ((block.attention.output.dense, block.layer_scale1), (block.mlp.fc2, block.layer_scale2)):
            gamma = scale.lambda1.data.float()
            layer.weight.data = (layer.weight.data.float() * gamma[:, None]).to(layer.weight.dtype)
            layer.bias.data = (layer.bias.data.float() * gamma).to(layer.bias.dtype)
        override(block, _block)
    for projector in (backbone.projector, backbone.cross_attn_projector):
        if projector is not None:
            for module in projector.modules():
                if isinstance(module, ConvX):
                    module.channels_last = True
            cudnn_hacc.route_convs(projector.modules())
    head: Any = net.segmentation_head
    if head is not None:
        head.factors = True
        for block in head.blocks:
            block.register_buffer("w_rsc", rsc(block.dwconv.weight), persistent=False)
            override(block, _depthwise_block)
    use_fast_sampling(net, sampled)
    side = net.arch.resolution // net.arch.patch_size
    net.transformer.kept = proposals((side, side), net.class_embed.weight.device)
