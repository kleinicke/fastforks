"""Florence-2's image and prompt encoders on our kernels, their layers fused."""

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


def dense(m: nn.Linear, x: torch.Tensor, *, act: int = 0, res: torch.Tensor | None = None) -> torch.Tensor:
    """act(m(x) + res)."""
    return linear(x, m.weight, m.bias, res, act=act, every=True, exact=True)


def packed(*layers: nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights and biases of linear layers with one input as one layer; theirs become views of it."""
    out = []
    for name in ("weight", "bias"):
        parts = [getattr(m, name) for m in layers]
        whole = torch.cat([p.detach() for p in parts])
        for p, view in zip(parts, whole.split([len(p) for p in parts]), strict=True):
            p.data = view
        out.append(whole)
    return out[0], out[1]


def feed_forward(m: Any, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - Transformers module
    """The two linear layers of `m` with GELU, plus `res`."""
    return dense(m.fc2, dense(m.fc1, x, act=GELU), res=res)


def _depthwise(conv: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - with our packed weight
    """conv(x) + x of a `[B, H, W, C]` map."""
    x = x.permute(0, 3, 1, 2)
    return dwconv(x, conv.packed, conv.bias, padding=conv.padding, res=x).permute(0, 2, 3, 1)


def _window_attention(m: Any, x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:  # noqa: ANN401
    """The attention in windows, plus x, of a `[B, H, W, C]` map whose sides are multiples of the window's."""
    b, h, w, c = x.shape
    s = m.window_size
    y = layer_norm_windows(x, (norm.weight, norm.bias, norm.eps), s).view(-1, s * s, c)
    q, k, v = dense(m.qkv, y).view(-1, s * s, 3, m.num_heads, c // m.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    y = F.scaled_dot_product_attention(q, k, v, scale=m.scale)
    y = dense(m.proj, y.transpose(1, 2).reshape(-1, s * s, c))
    return (x.view(b, h // s, s, w // s, s, c) + y.view(b, h // s, w // s, s, s, c).transpose(2, 3)).view(x.shape)


def _channel_attention(m: Any, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    """The attention between the channels of each group, plus `res`.

    It mixes the channels of a token as a matrix does, so that the matrix is multiplied into the projection.
    """
    n, c, d = x.shape[1] * x.shape[2], x.shape[3], x.shape[3] // m.groups
    qkv = dense(m.qkv, x)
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
    return feed_forward(self.ffn, self.norm2(y), y).permute(0, 3, 1, 2)


def _channel_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    y = _depthwise(self.conv1, x.permute(0, 2, 3, 1))
    y = _channel_attention(self.channel_attn, self.norm1(y), y)
    y = _depthwise(self.conv2, y)
    return feed_forward(self.ffn, self.norm2(y), y).permute(0, 3, 1, 2)


def fuse_vision(tower: Any) -> None:  # noqa: ANN401 - Transformers' DaViT
    """Replace the forward of every block of the vision tower."""
    for block in (b for stage in tower.blocks for b in stage):
        for part, forward in ((block.spatial_block, _spatial_block), (block.channel_block, _channel_block)):
            for conv in (part.conv1, part.conv2):
                conv.packed = rsc(conv.weight.detach())
            override(part, forward)


class Encoder:
    """The prompt encoder: `[1, N, C]` embeddings to their last hidden state."""

    def __init__(self, net: Any) -> None:  # noqa: ANN401 - Transformers' BART encoder
        """Pack the query, key and value layers."""
        self.net = net
        self.qkv = [packed(m.q_proj, m.k_proj, m.v_proj) for m in (layer.self_attn for layer in net.layers)]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Every token attends to all: one prompt, no padding. Post-norm layers."""
        at = self.net.embed_positions
        x = self.net.layernorm_embedding(x + at.weight[at.offset : at.offset + x.shape[1]])
        for layer, qkv in zip(self.net.layers, self.qkv, strict=True):
            m = layer.self_attn
            y = linear(x, *qkv, every=True, exact=True).view(1, -1, 3, m.num_heads, m.head_dim)
            q, k, v = y.permute(2, 0, 3, 1, 4).unbind(0)
            y = F.scaled_dot_product_attention(q, k, v, scale=m.scaling)
            x = layer.self_attn_layer_norm(dense(m.out_proj, y.transpose(1, 2).reshape(x.shape), res=x))
            x = layer.final_layer_norm(feed_forward(layer, x, x))
        return x
