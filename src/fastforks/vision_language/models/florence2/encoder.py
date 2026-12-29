"""Florence-2's prompt encoder, and the linear layers it shares with the decoder: plain, or our kernels' (`fused`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from torch import nn


class Linear(Protocol):
    """A linear layer with GELU and, behind it, a sum."""

    def __call__(  # noqa: D102 - the class's docstring
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None = None,
        res: torch.Tensor | None = None,
        *,
        gelu: bool = False,
    ) -> torch.Tensor: ...


def plain(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    *,
    gelu: bool = False,
) -> torch.Tensor:
    """`Linear` in PyTorch's operations."""
    y = F.linear(x, w, b)
    if gelu:
        y = F.gelu(y)
    return y if res is None else y + res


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


def feed_forward(linear: Linear, m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a layer of `net`
    """The two linear layers of `m` with GELU, plus `x`."""
    return linear(linear(x, m.fc1.weight, m.fc1.bias, gelu=True), m.fc2.weight, m.fc2.bias, x)


class Encoder:
    """The prompt encoder: `[1, N, C]` embeddings to their last hidden state."""

    def __init__(self, net: Any, linear: Linear) -> None:  # noqa: ANN401 - `net`'s BART encoder
        """Pack the query, key and value layers."""
        self.net, self.linear = net, linear
        self.qkv = [packed(m.q_proj, m.k_proj, m.v_proj) for m in (layer.self_attn for layer in net.layers)]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Every token attends to all: one prompt, no padding. Post-norm layers."""
        at, linear = self.net.embed_positions, self.linear
        x = self.net.layernorm_embedding(x + at.weight[at.offset : at.offset + x.shape[1]])
        for layer, qkv in zip(self.net.layers, self.qkv, strict=True):
            m = layer.self_attn
            q, k, v = linear(x, *qkv).view(1, -1, 3, m.num_heads, m.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            y = F.scaled_dot_product_attention(q, k, v, scale=m.scaling)
            y = linear(y.transpose(1, 2).reshape(x.shape), m.out_proj.weight, m.out_proj.bias, x)
            x = layer.self_attn_layer_norm(y)
            x = layer.final_layer_norm(feed_forward(linear, layer, x))
        return x
