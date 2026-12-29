"""Florence-2's image tower on our kernels, its layers fused, and the fused linear layers of its text networks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, linear, rsc
from fastforks.kernels import channel_attn
from fastforks.kernels.dw_conv import dwconv
from fastforks.kernels.torch_ln import layer_norm_windows

if TYPE_CHECKING:
    from torch import nn


def fused(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    *,
    gelu: bool = False,
) -> torch.Tensor:
    """`encoder.Linear` as one fused GEMM."""
    return linear(x, w, b, res, act=GELU if gelu else 0, every=True, exact=True)


def _dense(m: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return fused(x, m.weight, m.bias)


def _feed_forward(m: Any, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - the tower's MLP
    return fused(fused(x, m.fc1.weight, m.fc1.bias, gelu=True), m.fc2.weight, m.fc2.bias, res)


def _depthwise(conv: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - with our packed weight
    """conv(x) + x of a `[B, H, W, C]` map."""
    x = x.permute(0, 3, 1, 2)
    return dwconv(x, conv.packed, conv.bias, padding=conv.padding, res=x).permute(0, 2, 3, 1)


def _window_attention(m: Any, x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:  # noqa: ANN401
    """The attention in windows, plus x, of a `[B, H, W, C]` map whose sides are multiples of the window's."""
    b, h, w, c = x.shape
    s = m.window_size
    y = layer_norm_windows(x, (norm.weight, norm.bias, norm.eps), s).view(-1, s * s, c)
    q, k, v = _dense(m.qkv, y).view(-1, s * s, 3, m.num_heads, c // m.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    y = F.scaled_dot_product_attention(q, k, v, scale=m.scale)
    y = _dense(m.proj, y.transpose(1, 2).reshape(-1, s * s, c))
    return (x.view(b, h // s, s, w // s, s, c) + y.view(b, h // s, w // s, s, s, c).transpose(2, 3)).view(x.shape)


def _channel_attention(m: Any, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    """The attention between the channels of each group, plus `res`.

    It mixes the channels of a token as a matrix does, so that the matrix is multiplied into the projection.
    """
    n, c, d = x.shape[1] * x.shape[2], x.shape[3], x.shape[3] // m.groups
    qkv = _dense(m.qkv, x)
    out = []
    for tokens, r in zip(qkv.view(-1, n, 3 * c), res, strict=True):
        p = channel_attn.scores(tokens[None], m.groups, scale=n**-0.5)[0].softmax(-1)
        w = torch.bmm(m.proj.weight.view(c, m.groups, d).transpose(0, 1), p.half())
        out.append(
            linear(
                tokens[:, 2 * c :], w.transpose(0, 1).reshape(c, c), m.proj.bias, r.view(n, c), every=True, exact=True
            )
        )
    return torch.cat(out).view(x.shape) if len(out) > 1 else out[0].view(x.shape)


def _spatial_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    y = _window_attention(self.window_attn, _depthwise(self.conv1, x.permute(0, 2, 3, 1)), self.norm1)
    y = _depthwise(self.conv2, y)
    return _feed_forward(self.ffn, self.norm2(y), y).permute(0, 3, 1, 2)


def _channel_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    y = _depthwise(self.conv1, x.permute(0, 2, 3, 1))
    y = _channel_attention(self.channel_attn, self.norm1(y), y)
    y = _depthwise(self.conv2, y)
    return _feed_forward(self.ffn, self.norm2(y), y).permute(0, 3, 1, 2)


def fuse_vision(tower: Any) -> None:  # noqa: ANN401 - `net`'s DaViT
    """Replace the forward of every block of the vision tower."""
    for block in (b for stage in tower.blocks for b in stage):
        for part, forward in ((block.spatial_block, _spatial_block), (block.channel_block, _channel_block)):
            for conv in (part.conv1, part.conv2):
                conv.packed = rsc(conv.weight.detach())
            override(part, forward)
