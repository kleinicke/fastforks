"""RT-DETRv2's decoder in kernels mode (`net.Decoder` in fused passes, see `_rtdetr_kernels`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks._optimize import conv_ops
from fastforks.detection._rtdetr_consts import HEADS, LN_EPS
from fastforks.detection._rtdetr_kernels import Gemm, Head, Selection, SelfAttention, full, memory
from fastforks.kernels import detr_decoder as ops

from .net import EMB, LEVELS, POINTS

if TYPE_CHECKING:
    import torch

    from .net import Decoder as Net


class _Layer:
    def __init__(self, layer: Any, head: Any) -> None:  # noqa: ANN401 - a `net.DecoderLayer` and its box head
        cross = layer.cross_attn
        self.attn, self.norm1 = SelfAttention(layer.self_attn), full(layer.norm1)
        self.sampling = Gemm.of(cross.sampling_offsets, cross.attention_weights)
        self.scale, self.out, self.norm2 = cross.num_points_scale.float(), Gemm.of(cross.output_proj), full(layer.norm2)
        self.fc1, self.fc2 = Gemm.of(layer.linear1, act=conv_ops.RELU), Gemm.of(layer.linear2)
        self.norm3, self.head = full(layer.norm3), Head(head, conv_ops.RELU)

    def __call__(
        self, x: torch.Tensor, ref: torch.Tensor, maps: list[torch.Tensor], position: torch.Tensor, batch: int
    ) -> torch.Tensor:
        """As `net.DecoderLayer`."""
        x, query = ops.layer_norm(self.attn(x, position, batch), self.norm1, LN_EPS, plus=position)
        y = ops.deform(self.sampling(query), ref, self.scale, maps, [POINTS] * LEVELS, HEADS)
        x, _ = ops.layer_norm(self.out(y, res=x), self.norm2, LN_EPS)
        return ops.layer_norm(self.fc2(self.fc1(x), res=x), self.norm3, LN_EPS)[0]


class Decoder:
    """Projected encoder maps -> the best (query, class) pairs."""

    def __init__(self, net: Net, picks: int) -> None:
        """`net` in its compute dtypes on the device; `picks`: detections per image."""
        enc: Any = net.enc_output
        n, heads = net.eval_layers, (enc.proj, enc.norm, net.enc_score_head, net.enc_bbox_head)
        self.select = Selection(net.anchors, heads, net.query_pos_head, net.queries, silu=False)
        layers: Any = net.decoder.layers
        self.layers = [_Layer(m, h) for m, h in zip(layers[:n], net.dec_bbox_head[:n], strict=True)]
        self.values = Gemm.of(*(m.cross_attn.value_proj for m in layers[:n]))
        self.score, self.picks = Gemm.of(net.dec_score_head[n - 1]), picks

    def __call__(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Maps `[B, d, h, w]` -> scores `[B, k]`, classes and boxes (`x0, y0, x1, y1`; 0..1)."""
        mem, shapes = memory(feats)
        batch, last = len(mem), len(self.layers) - 1
        x, ref, position = self.select(mem, shapes)
        values = self.values(mem.reshape(-1, EMB)).view(batch, -1, len(self.layers) * EMB)
        split = values.split([h * w for h, w in shapes], dim=1)
        for i, layer in enumerate(self.layers):
            maps = [
                v.unflatten(1, s)[..., i * EMB : (i + 1) * EMB] for v, s in zip(split, shapes, strict=True)
            ]  # the layer's own projection
            x = layer(x, ref, maps, position, batch)
            head = layer.head.hidden(x), layer.head.last, ref
            ref, hidden, _ = ops.boxes(head, position=self.select.first if i < last else None)
            if i < last:
                position = self.select.embed(hidden)
        return ops.pick_boxes(self.score(x), None, ref, self.select.classes, self.picks, batch)
