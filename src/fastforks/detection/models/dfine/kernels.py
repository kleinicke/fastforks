"""D-FINE's decoder in kernels mode (`net.Decoder` in fused passes, see `_rtdetr_kernels`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._optimize import conv_ops
from fastforks.detection._rtdetr_consts import HEADS, LN_EPS
from fastforks.detection._rtdetr_kernels import Gemm, Head, Selection, SelfAttention, full, memory
from fastforks.kernels import detr_decoder as ops

if TYPE_CHECKING:
    from .net import DecoderLayer, DFine

_POSITION = 10.0  # fixed: the position embedding's limit
_DISTANCES = 4 * ops.BINS


class _Layer:
    def __init__(self, layer: DecoderLayer, act: int) -> None:
        cross, gate = layer.encoder_attn, layer.gateway
        self.attn, self.norm1 = SelfAttention(layer.self_attn), full(layer.self_attn_layer_norm)
        self.sampling = Gemm.of(cross.sampling_offsets, cross.attention_weights)
        self.points, self.scale = cross.points, cross.get_buffer("num_points_scale").float()
        self.gate, self.norm2 = Gemm.of(gate.gate, act=conv_ops.SIGMOID), full(gate.norm)
        self.fc1, self.fc2, self.norm3 = Gemm.of(layer.fc1, act=act), Gemm.of(layer.fc2), full(layer.final_layer_norm)

    def __call__(  # noqa: PLR0913, PLR0917 - as `net.DecoderLayer`
        self,
        x: torch.Tensor,
        ref: torch.Tensor,
        maps: list[torch.Tensor],
        position: torch.Tensor,
        batch: int,
        before: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's output, and it + the one of the layer `before`."""
        rows, d = x.shape
        pair = x.new_empty((rows, 2 * d))  # the gate's input
        x = self.attn(x, position, batch, _POSITION)
        x, query = ops.layer_norm(x, self.norm1, LN_EPS, plus=position, limit=_POSITION, out=pair[:, :d])
        ops.deform(self.sampling(query), ref, self.scale, maps, self.points, HEADS, pair[:, d:])
        x, _ = ops.layer_norm(pair, self.norm2, LN_EPS, gate=self.gate(pair))
        return ops.layer_norm(self.fc2(self.fc1(x), res=x), self.norm3, LN_EPS, plus=before)


class Decoder:
    """Encoder maps -> the best (query, class) pairs."""

    def __init__(self, net: DFine, picks: int) -> None:
        """`net` in its compute dtypes on the device; `picks`: detections per image."""
        dec = net.decoder
        silu = dec.layers[0].act is torch.nn.functional.silu
        act = conv_ops.SILU if silu else conv_ops.RELU
        heads = *net.enc_output, net.enc_score_head, net.enc_bbox_head
        self.select = Selection(net.anchors, heads, dec.query_pos_head, net.queries, silu=silu)
        self.layers = [_Layer(m, act) for m in dec.layers]  # ty: ignore[invalid-argument-type]
        self.first = Head(dec.pre_bbox_head, act)
        heads: Any = dec.bbox_embed
        self.bins = [[*(Gemm.of(m, act=act) for m in e.layers[:-1]), Gemm.of(e.layers[-1])] for e in heads]
        self.score, self.quality = Gemm.of(dec.class_embed), (full(dec.lqe.layers[0]), full(dec.lqe.layers[1]))
        self.project, self.reg_scale = dec.project.float(), dec.reg_scale
        self.silu, self.picks = silu, picks

    def __call__(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Maps `[B, d, h, w]` -> scores `[B, k]`, classes and boxes (`x0, y0, x1, y1`; 0..1)."""
        mem, shapes = memory(feats)
        maps, batch, last = [f.permute(0, 2, 3, 1) for f in feats], len(mem), len(self.layers) - 1
        x, ref, position = self.select(mem, shapes)
        logits, base, before, quality = ref.new_empty((len(ref), _DISTANCES)), torch.empty_like(ref), None, None
        for i, layer in enumerate(self.layers):
            x, both = layer(x, ref, maps, position, batch, before)
            before = x
            for m in self.bins[i]:
                both = m(both)
            ref, hidden, quality = ops.boxes(
                None if i else (self.first.hidden(x), self.first.last, ref),
                base,
                ops.Dist(both, logits, self.project, self.reg_scale),
                self.select.first if i < last else None,
                self.quality if i == last else None,
                silu=self.silu,
            )
            if i < last:
                position = self.select.embed(hidden)
        return ops.pick_boxes(self.score(x), quality, ref, self.select.classes, self.picks, batch)
