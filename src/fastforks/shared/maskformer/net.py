"""Mask2Former and OneFormer (Swin backbones) under transformers' names, which the checkpoints use.

One image at a time, no padding mask, the last decoder layer's prediction only. Both share the pixel decoder and the
masked-attention decoder; OneFormer's queries come from a small transformer over the 1/4-resolution features, started
from the task's token.

- Only the last prediction forms full-size masks: the earlier ones feed just the next layer's attention mask, and
  bilinear resizing is linear (`resize(E F) = E resize(F)`), so they are formed from the resized features.
- The sine positions are computed in float32 (transformers: in the run dtype).
"""

from __future__ import annotations

import itertools
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.mlx_cast import to_run_dtype
from fastforks.shared.deformable import DeformableAttention, cell_centres
from fastforks.shared.hf_net import Network, attention, swin
from fastforks.shared.sine_position import detr_position

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fastforks.shared.hf_net import Config

__all__ = ["Mask2Former", "OneFormer"]

LEVELS, POINTS = 3, 4  # fixed: of the pixel decoder


class Positions(nn.Module):
    """DETR's sine positions of a map."""

    def __init__(self, width: int) -> None:
        """`width`: channels, half of them for each axis."""
        super().__init__()
        self.num_position_features = width // 2
        # On the instance: `mlx_skeleton`, from which the MLX port reads them, stores no class attributes.
        self.temperature, self.normalize, self.scale = 10000.0, True, 2 * math.pi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[1, H * W, C]` for the map `x`, in its dtype."""
        table = detr_position(*x.shape[2:], 2 * self.num_position_features, x.device, self.temperature)
        return to_run_dtype(table, x.dtype)


class PixelDecoderLayer(nn.Module):
    """Deformable self-attention of the levels' tokens and the ReLU MLP."""

    def __init__(self, width: int, heads: int, hidden: int) -> None:
        """Create the layer."""
        super().__init__()
        self.self_attn = DeformableAttention(width, heads, LEVELS, POINTS)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.activation_fn: nn.Module = nn.ReLU()
        self.fc1, self.fc2 = nn.Linear(width, hidden), nn.Linear(hidden, width)
        self.final_layer_norm = nn.LayerNorm(width)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, ref: torch.Tensor, shapes: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        """The tokens `[B, S, C]` of the levels `shapes`; `ref` are their places."""
        x = self.self_attn_layer_norm(x + self.self_attn(x + pos, ref, x, shapes))
        return self.final_layer_norm(x + self.fc2(self.activation_fn(self.fc1(x))))


class _Layers(nn.Module):
    def __init__(self, layers: Sequence[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)


class PixelDecoder(nn.Module):
    """The backbone's maps (1/4 .. 1/32) -> mask features at 1/4 and three levels for the decoder."""

    def __init__(self, c: Config, inputs: Sequence[int], width: int, mask_width: int) -> None:
        """`inputs`: the channels of the maps, 1/4 first."""
        super().__init__()
        self.position_embedding = Positions(width)
        self.level_embed = nn.Parameter(torch.zeros(LEVELS, width))
        self.input_projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(n, width, 1), nn.GroupNorm(32, width)) for n in inputs[:0:-1]
        )
        self.encoder = _Layers([
            PixelDecoderLayer(width, c.num_attention_heads, c.encoder_feedforward_dim) for _ in range(c.encoder_layers)
        ])  # fmt: skip
        self.mask_projection = nn.Conv2d(width, mask_width, 1)
        self.adapter_1 = nn.Sequential(nn.Conv2d(inputs[0], width, 1, bias=False), nn.GroupNorm(32, width))
        self.layer_1 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(32, width), nn.ReLU()
        )

    def forward(self, maps: Sequence[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The mask features `[B, C, H/4, W/4]` and the levels, 1/32 first."""
        levels = [project(x) for project, x in zip(self.input_projections, maps[:0:-1], strict=True)]
        shapes = [(x.shape[2], x.shape[3]) for x in levels]
        pos = torch.cat([self.position_embedding(x) + e for x, e in zip(levels, self.level_embed, strict=True)], 1)
        x = torch.cat([x.flatten(2).transpose(1, 2) for x in levels], 1)
        ref = cell_centres(shapes, x)
        for layer in self.encoder.layers:
            x = layer(x, pos, ref, shapes)
        parts = zip(x.split([h * w for h, w in shapes], 1), shapes, strict=True)
        levels = [x.transpose(1, 2).unflatten(2, shape) for x, shape in parts]
        fine = self.adapter_1(maps[0])
        y = self.layer_1(fine + F.interpolate(levels[-1], fine.shape[2:], mode="bilinear", align_corners=False))
        return self.mask_projection(y), levels


class _PixelLevel(nn.Module):
    def __init__(self, c: Config, width: int, mask_width: int) -> None:
        super().__init__()
        self.encoder = swin.SwinBackbone(c.backbone_config)
        self.decoder = PixelDecoder(c, list(self.encoder.widths.values()), width, mask_width)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.decoder(self.encoder(x))


class PackedAttention(nn.Module):
    """`nn.MultiheadAttention`'s parameters, batch first; `keep` marks the keys that a query reads."""

    linear: Callable[..., torch.Tensor] = staticmethod(F.linear)  # kernels: fused GEMMs

    def __init__(self, width: int, heads: int) -> None:
        """Create the projections."""
        super().__init__()
        self.num_heads = heads
        self.in_proj_weight = nn.Parameter(torch.zeros(3 * width, width))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * width))
        self.out_proj = nn.Linear(width, width)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`[B, Q, C]` and `[B, S, C]` -> `[B, Q, C]`."""
        parts = zip((q, k, v), self.in_proj_weight.chunk(3), self.in_proj_bias.chunk(3), strict=True)
        y = attention(*(self.linear(x, w, b) for x, w, b in parts), self.num_heads, mask=keep)
        return self.linear(y, self.out_proj.weight, self.out_proj.bias)


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.num_heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(width, width) for _ in range(4))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.out_proj(attention(self.q_proj(q), self.k_proj(k), self.v_proj(v), self.num_heads))


class _Block(nn.Module):
    def __init__(self, linears: Sequence[int], *, last: bool) -> None:
        super().__init__()
        self.add_module("0", nn.Linear(linears[0], linears[1]))
        self.add_module("1", nn.Identity() if last else nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.children():
            x = m(x)
        return x


def _mlp(*sizes: int) -> nn.Sequential:
    """Linear layers with ReLU between them."""
    pairs = list(itertools.pairwise(sizes))
    return nn.Sequential(*(_Block(p, last=i == len(pairs) - 1) for i, p in enumerate(pairs)))


class _Head(nn.Module):
    """An MLP as the module `layers`."""

    def __init__(self, *sizes: int) -> None:
        super().__init__()
        self.layers = _mlp(*sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _Decoder(nn.Module):
    """The masked-attention decoder: every layer reads one level, inside the mask that its queries predicted so far."""

    layers: Any

    def head(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The normed queries and their mask embeddings."""
        raise NotImplementedError

    def decode(
        self, x: torch.Tensor, pos: torch.Tensor, levels: Sequence[Sequence[torch.Tensor]], features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Queries `x` and their positions; per level its size, tokens and positions -> normed queries, mask logits."""
        small = [F.interpolate(features, m.shape[2:], mode="bilinear", align_corners=False) for m, _, _ in levels]
        for i, layer in enumerate(self.layers):
            _, memory, memory_pos = levels[i % LEVELS]
            masks = torch.einsum("bqc,bchw->bqhw", self.head(x)[1], small[i % LEVELS])
            keep = (masks.sigmoid() >= 0.5).flatten(2)[:, None]  # noqa: PLR2004 - inside the mask
            keep = keep | ~keep.any(-1, keepdim=True)  # an empty mask reads everything
            x = layer(x, pos, memory, memory_pos, keep)
        x, embedding = self.head(x)
        return x, torch.einsum("bqc,bchw->bqhw", embedding, features)


class _Transformer(nn.Module):
    """The decoder's inputs: the learned queries and the levels with their positions."""

    decoder: Any

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.position_embedder = Positions(c.hidden_dim)
        self.queries_embedder = nn.Embedding(c.num_queries, c.hidden_dim)
        self.level_embed = nn.Embedding(LEVELS, c.hidden_dim)

    def levels(self, maps: Sequence[torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        return [
            (m, m.flatten(2).transpose(1, 2) + e, self.position_embedder(m))
            for m, e in zip(maps, self.level_embed.weight, strict=True)
        ]


class _Model(nn.Module):
    pixel_level_module: Any
    transformer_module: Any


class _Mask2FormerLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_dim
        self.self_attn = _Attention(n, c.num_attention_heads)
        self.self_attn_layer_norm = nn.LayerNorm(n)
        self.cross_attn = PackedAttention(n, c.num_attention_heads)
        self.cross_attn_layer_norm = nn.LayerNorm(n)
        self.fc1, self.fc2 = nn.Linear(n, c.dim_feedforward), nn.Linear(c.dim_feedforward, n)
        self.final_layer_norm = nn.LayerNorm(n)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, memory: torch.Tensor, memory_pos: torch.Tensor, keep: torch.Tensor
    ) -> torch.Tensor:
        x = self.cross_attn_layer_norm(x + self.cross_attn(x + pos, memory + memory_pos, memory, keep))
        q = x + pos
        x = self.self_attn_layer_norm(x + self.self_attn(q, q, x))
        return self.final_layer_norm(x + self.fc2(F.relu(self.fc1(x))))


class _MaskPredictor(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.mask_embedder = _mlp(c.hidden_dim, c.hidden_dim, c.hidden_dim, c.mask_feature_size)


class _Mask2FormerDecoder(_Decoder):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Mask2FormerLayer(c) for _ in range(c.decoder_layers - 1))
        self.layernorm = nn.LayerNorm(c.hidden_dim)
        self.mask_predictor = _MaskPredictor(c)

    def head(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.layernorm(x)
        return x, self.mask_predictor.mask_embedder(x)


class _Mask2FormerTransformer(_Transformer):
    def __init__(self, c: Config) -> None:
        super().__init__(c)
        self.queries_features = nn.Embedding(c.num_queries, c.hidden_dim)
        self.decoder = _Mask2FormerDecoder(c)

    def forward(self, features: torch.Tensor, maps: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x, pos = self.queries_features.weight[None], self.queries_embedder.weight[None]
        return self.decoder.decode(x, pos, self.levels(maps), features)


_PREFIX = "model.pixel_level_module.encoder"
_SHARED = {
    "backbone_config": swin.DEFAULTS, "hidden_dim": 256, "encoder_feedforward_dim": 1024, "encoder_layers": 6,
    "decoder_layers": 10, "num_attention_heads": 8, "dim_feedforward": 2048, "pre_norm": False,
}  # fmt: skip


def _check(c: Config, width: int) -> None:
    if c.pre_norm or width != c.hidden_dim:
        msg = "MaskFormers with pre-norm layers or different decoder widths are not supported"
        raise ValueError(msg)


class Mask2Former(Network):
    """transformers' `Mask2FormerForUniversalSegmentation`."""

    DEFAULTS = MappingProxyType({**_SHARED, "feature_size": 256, "mask_feature_size": 256, "num_queries": 100})
    RENAMES = swin.renames(_PREFIX)
    UNUSED = ("criterion.",)

    def __init__(self, config: Config) -> None:
        """Create the network."""
        super().__init__()
        _check(config, config.feature_size)
        self.config = config
        self.model = _Model()
        self.model.pixel_level_module = _PixelLevel(config, config.feature_size, config.mask_feature_size)
        self.model.transformer_module = _Mask2FormerTransformer(config)
        self.class_predictor = nn.Linear(config.hidden_dim, config.num_labels + 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`[1, 3, H, W]` (sides multiples of 32) -> mask logits `[1, Q, H/4, W/4]`, class logits `[1, Q, C + 1]`."""
        x, masks = self.model.transformer_module(*self.model.pixel_level_module(x))
        return masks, self.class_predictor(x)


class _CrossAttention(nn.Module):
    def __init__(self, n: int, heads: int) -> None:
        super().__init__()
        self.multihead_attn = PackedAttention(n, heads)
        self.norm = nn.LayerNorm(n)


class _SelfAttention(nn.Module):
    def __init__(self, n: int, heads: int) -> None:
        super().__init__()
        self.self_attn = _Attention(n, heads)
        self.norm = nn.LayerNorm(n)


class _Ffn(nn.Module):
    def __init__(self, n: int, hidden: int) -> None:
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(n, hidden), nn.Linear(hidden, n)
        self.norm = nn.LayerNorm(n)


class _OneFormerLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.cross_attn = _CrossAttention(c.hidden_dim, c.num_attention_heads)
        self.self_attn = _SelfAttention(c.hidden_dim, c.num_attention_heads)
        self.ffn = _Ffn(c.hidden_dim, c.dim_feedforward)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, memory: torch.Tensor, memory_pos: torch.Tensor, keep: torch.Tensor
    ) -> torch.Tensor:
        cross, own, ffn = self.cross_attn, self.self_attn, self.ffn
        x = cross.norm(x + cross.multihead_attn(x + pos, memory + memory_pos, memory, keep))
        q = x + pos
        x = own.norm(x + own.self_attn(q, q, x))
        return ffn.norm(x + ffn.linear2(F.relu(ffn.linear1(x))))


class _QueryLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_dim
        self.self_attn = PackedAttention(n, c.num_attention_heads)
        self.multihead_attn = PackedAttention(n, c.num_attention_heads)
        self.linear1, self.linear2 = nn.Linear(n, c.dim_feedforward), nn.Linear(c.dim_feedforward, n)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(n) for _ in range(3))

    def forward(self, x: torch.Tensor, pos: torch.Tensor, keys: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = x + pos
        x = self.norm1(x + self.self_attn(q, q, x))
        x = self.norm2(x + self.multihead_attn(x + pos, keys, memory))
        return self.norm3(x + self.linear2(F.relu(self.linear1(x))))


class _QueryDecoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_QueryLayer(c) for _ in range(c.query_dec_layers))
        self.norm = nn.LayerNorm(c.hidden_dim)


class QueryTransformer(nn.Module):
    """OneFormer's queries from the image, computed in float32 in a network of any dtype."""

    memory_dtype = torch.float32  # kernels: float16 keys and values

    def __init__(self, c: Config) -> None:
        """Create the network."""
        super().__init__()
        self.decoder = _QueryDecoder(c)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, memory: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
        """Queries and their positions, the tokens and the positions of the memory -> the queries, in their dtype."""
        dtype, memory, places = x.dtype, memory.to(self.memory_dtype), places.to(self.memory_dtype)
        x, pos, keys = x.float(), pos.float(), memory + places
        for layer in self.decoder.layers:
            x = layer(x, pos, keys, memory)
        return self.decoder.norm(x).to(dtype)


class _OneFormerDecoder(_Decoder):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_dim
        self.query_transformer = QueryTransformer(c)
        self.decoder_norm = nn.LayerNorm(n)
        self.layers = nn.ModuleList(_OneFormerLayer(c) for _ in range(c.decoder_layers - 1))
        self.query_input_projection = nn.Conv2d(c.mask_dim, n, 1)
        self.class_embed = nn.Linear(n, c.num_labels + 1)
        self.mask_embed = _Head(n, n, n, c.mask_dim)

    def head(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.decoder_norm(x)
        return x, self.mask_embed(x)


class _OneFormerTransformer(_Transformer):
    def __init__(self, c: Config) -> None:
        super().__init__(c)
        self.decoder = _OneFormerDecoder(c)

    def forward(
        self, features: torch.Tensor, maps: Sequence[torch.Tensor], task: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d, pos = self.decoder, self.queries_embedder.weight[None]
        task = d.decoder_norm(task)[:, None]
        places = d.query_input_projection(features).flatten(2).transpose(1, 2)
        memory = self.position_embedder(features)  # as the authors: the positions are the values
        x = d.query_transformer(task.expand(-1, pos.shape[1] - 1, -1), pos[:, :-1], memory, places)
        return d.decode(torch.cat((x, task), 1), pos, self.levels(maps), features)


class _Task(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.task_mlp = _Head(c.task_seq_len, c.hidden_dim, c.hidden_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """The task token `[1, C]` of the token ids `[1, task_seq_len]`, float."""
        return self.task_mlp(ids)


class OneFormer(Network):
    """transformers' `OneFormerForUniversalSegmentation`."""

    DEFAULTS = MappingProxyType({
        **_SHARED, "conv_dim": 256, "mask_dim": 256, "num_queries": 150, "query_dec_layers": 2, "task_seq_len": 77,
        "use_task_norm": True,
    })  # fmt: skip
    RENAMES = swin.renames(_PREFIX)
    UNUSED = ("criterion.", "model.text_mapper.")

    def __init__(self, config: Config) -> None:
        """Create the network."""
        super().__init__()
        _check(config, config.conv_dim)
        if not config.use_task_norm:
            msg = "OneFormer without the task token's norm is not supported"
            raise ValueError(msg)
        self.config = config
        self.model = _Model()
        self.model.pixel_level_module = _PixelLevel(config, config.conv_dim, config.mask_dim)
        self.model.transformer_module = _OneFormerTransformer(config)
        self.model.task_encoder = _Task(config)

    def forward(self, x: torch.Tensor, task: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`Mask2Former.forward` for the task token `[1, C]` (`model.task_encoder`)."""
        tm = self.model.transformer_module
        x, masks = tm(*self.model.pixel_level_module(x), task)
        return masks, tm.decoder.class_embed(x)
