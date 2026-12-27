"""The decoder of the RT-DETR-style families in kernels mode: fused fp16 GEMMs and `detr_decoder` between them.

The same equations as the networks' `forward` in fewer passes. fp32: the sums of all kernels, the boxes and the edge
distributions; the products that `float_heads` keeps in float32 take fp16 rows (TF32 GEMMs round to as many bits).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._optimize import conv_ops
from fastforks.detection._rtdetr_consts import HEADS, LN_EPS
from fastforks.kernels import detr_decoder as ops

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.detection._rtdetr import AnchorTable, Mlp

INF = math.inf


class Gemm:
    """`act(x w^T + b + res)` on fp16 rows, of one or several `nn.Linear`s side by side (+ zero outputs up to 8 n)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, act: int = 0) -> None:
        """`act`: a `conv_ops` code."""
        pad = -weight.shape[0] % 8
        self.w = F.pad(weight.detach(), (0, 0, 0, pad)).half() if pad else weight.detach().half()
        self.b, self.act = (F.pad(bias.detach(), (0, pad)) if pad else bias.detach()).half(), act

    @classmethod
    def of(cls, *layers: Any, act: int = 0) -> Gemm:  # noqa: ANN401 - `nn.Linear`s
        """The layers' outputs side by side (one layer: its own weight if that is fp16 already)."""
        if len(layers) == 1:
            return cls(layers[0].weight, layers[0].bias, act)
        return cls(torch.cat([m.weight for m in layers]), torch.cat([m.bias for m in layers]), act)

    def __call__(self, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
        """`[rows, in]` -> `[rows, out]`."""
        return conv_ops.linear(x, self.w, self.b, res, act=self.act, every=True)


def full(m: Any) -> ops.Linear:  # noqa: ANN401 - an `nn.Linear` or `nn.LayerNorm`
    """A layer's weight and bias in float32."""
    return ops.Linear(m.weight.detach().float().contiguous(), m.bias.detach().float().contiguous())


class Head:
    """An `Mlp`: all layers but the last as fused GEMMs, the last one's weights for `detr_decoder.boxes`."""

    def __init__(self, mlp: Mlp, act: int) -> None:
        """`act`: a `conv_ops` code."""
        *first, last = mlp.layers
        self.first, self.last = [Gemm.of(m, act=act) for m in first], full(last)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """The last hidden layer."""
        for m in self.first:
            x = m(x)
        return x


class SelfAttention:
    """`x + attention(x + position)`."""

    def __init__(self, attn: Any) -> None:  # noqa: ANN401 - `_attention.Attention`
        """Queries and keys as one GEMM."""
        w, b, d = attn.in_proj_weight, attn.in_proj_bias, attn.out_proj.in_features
        self.qk, self.v, self.out = Gemm(w[: 2 * d], b[: 2 * d]), Gemm(w[2 * d :], b[2 * d :]), Gemm.of(attn.out_proj)

    def __call__(self, x: torch.Tensor, position: torch.Tensor, batch: int, limit: float = INF) -> torch.Tensor:
        """`x`, `position` (limited to +-`limit`): `[batch * queries, d]`."""
        rows, d = x.shape
        qk = self.qk(ops.add_limited(x, position, limit))
        q, k, v = (
            t.reshape(batch, rows // batch, HEADS, d // HEADS).transpose(1, 2)
            for t in (qk[:, :d], qk[:, d:], self.v(x))
        )
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(rows, d), res=x)


class Selection:
    """The query selection: the encoder's best tokens, their boxes and the position head's hidden layer."""

    def __init__(self, anchors: AnchorTable, layers: Sequence[Any], position: Mlp, queries: int, *, silu: bool) -> None:
        """`layers`: the projection, its norm, the class head, the box head; `position`: the queries' position head."""
        proj, norm, score, box = layers
        self.anchors, self.queries, self.silu, self.classes = anchors, queries, silu, score.out_features
        act = conv_ops.SILU if silu else conv_ops.RELU
        self.proj, self.fill, self.norm, self.score = Gemm.of(proj), full(proj).bias, full(norm), Gemm.of(score)
        self.box = Head(box, act)
        (first, last) = position.layers
        self.first, self.position = full(first), Gemm.of(last)

    def __call__(
        self, mem: torch.Tensor, shapes: list[tuple[int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Memory `[B, S, d]` -> queries `[B * Q, d]`, boxes and position embedding."""
        b, tokens, d = mem.shape
        anchors, valid = self.anchors(shapes, mem)
        rows, _ = ops.layer_norm(self.proj(mem.reshape(-1, d)), self.norm, LN_EPS, valid=valid, fill=self.fill)
        best = ops.best(self.score(rows), self.classes)
        k = min(self.queries, tokens)  # fewer memory slots than queries below ~ 250 px
        # `float`: the anchors have the default dtype
        x, prior = ops.pick_rows(best, rows, anchors[0].float().contiguous(), k, b)
        ref, hidden, _ = ops.boxes(
            (self.box.hidden(x), self.box.last, prior), position=self.first, logits=True, silu=self.silu
        )
        return x, ref, self.embed(hidden)

    def embed(self, hidden: torch.Tensor | None) -> torch.Tensor:
        """The position embedding of `boxes`' hidden layer."""
        if hidden is None:
            raise AssertionError
        return self.position(hidden)


def memory(feats: Sequence[torch.Tensor]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Channels-last maps `[B, d, h, w]` -> their tokens `[B, S, d]`, level after level, and the levels' sizes."""
    maps = [f.permute(0, 2, 3, 1) for f in feats]
    return torch.cat([m.flatten(1, 2) for m in maps], dim=1), [(int(m.shape[1]), int(m.shape[2])) for m in maps]
