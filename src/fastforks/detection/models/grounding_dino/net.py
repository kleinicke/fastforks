"""Grounding DINO, MM-Grounding-DINO and LLMDet under transformers' names, which the checkpoints use.

One caption without padding, images without padding. The last layer's heads are in `model.py`.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.mlx_cast import to_run_dtype
from fastforks.shared.deformable import DeformableAttention, cell_centres
from fastforks.shared.hf_net import Network, activation, attention, swin
from fastforks.shared.sine_position import detr_position

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.shared.hf_net import Config

_BERT = {
    "vocab_size": 30522, "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
    "intermediate_size": 3072, "hidden_act": "gelu", "max_position_embeddings": 512, "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
}  # fmt: skip


class Vision(NamedTuple):
    """The projected image pyramid."""

    tokens: torch.Tensor  # [B, N, C], the levels one after the other
    positions: torch.Tensor  # [N, C]
    shapes: list[tuple[int, int]]


class _BertEmbeddings(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(c.vocab_size, c.hidden_size)
        self.position_embeddings = nn.Embedding(c.max_position_embeddings, c.hidden_size)
        self.token_type_embeddings = nn.Embedding(c.type_vocab_size, c.hidden_size)
        self.LayerNorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = self.word_embeddings(ids) + self.token_type_embeddings.weight[0]
        return self.LayerNorm(x + self.position_embeddings(positions))


class _Qkv(nn.Module):
    def __init__(self, n: int, heads: int) -> None:
        super().__init__()
        self.num_attention_heads = heads
        self.query, self.key, self.value = nn.Linear(n, n), nn.Linear(n, n), nn.Linear(n, n)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return attention(self.query(q), self.key(k), self.value(v), self.num_attention_heads, mask=mask)


class _BertOutput(nn.Module):
    def __init__(self, c: Config, inputs: int) -> None:
        super().__init__()
        self.dense = nn.Linear(inputs, c.hidden_size)
        self.LayerNorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)


class _BertAttention(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.self = _Qkv(c.hidden_size, c.num_attention_heads)
        self.output = _BertOutput(c, c.hidden_size)


class _BertIntermediate(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.dense = nn.Linear(c.hidden_size, c.intermediate_size)
        self.act = activation(c.hidden_act)


class _BertLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.attention = _BertAttention(c)
        self.intermediate = _BertIntermediate(c)
        self.output = _BertOutput(c, c.intermediate_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.attention.output
        x = out.LayerNorm(x + out.dense(self.attention.self(x, x, x, mask)))
        y = self.intermediate.act(self.intermediate.dense(x))
        return self.output.LayerNorm(x + self.output.dense(y))


class _BertEncoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layer = nn.ModuleList(_BertLayer(c) for _ in range(c.num_hidden_layers))


class Bert(nn.Module):
    """BERT without the pooler."""

    def __init__(self, c: Config) -> None:
        """Create the network."""
        super().__init__()
        self.embeddings = _BertEmbeddings(c)
        self.encoder = _BertEncoder(c)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Token ids `[B, T]`, which tokens each token reads `[B, T, T]`, position ids `[B, T]` -> `[B, T, C]`."""
        x = self.embeddings(ids, positions)
        for layer in self.encoder.layer:
            x = layer(x, mask[:, None])
        return x


class _ConvEncoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.model = swin.SwinBackbone(c)


class _Backbone(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.conv_encoder = _ConvEncoder(c)


class _Attention(_Qkv):
    def __init__(self, n: int, heads: int) -> None:
        super().__init__(n, heads)
        self.out_proj = nn.Linear(n, n)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.out_proj(super().forward(q, k, v, mask))


class _TextEnhancer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n, hidden = c.d_model, c.encoder_ffn_dim // 2
        self.self_attn = _Attention(n, c.encoder_attention_heads // 2)
        self.fc1, self.fc2 = nn.Linear(n, hidden), nn.Linear(hidden, n)
        self.layer_norm_before = nn.LayerNorm(n, c.layer_norm_eps)
        self.layer_norm_after = nn.LayerNorm(n, c.layer_norm_eps)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = x + pos
        x = self.layer_norm_before(x + self.self_attn(q, q, x, mask))
        return self.layer_norm_after(x + self.fc2(F.relu(self.fc1(x))))


class BiAttention(nn.Module):
    """The image tokens read the text and the text reads the image tokens, with the same logits."""

    def __init__(self, c: Config) -> None:
        """Create the projections."""
        super().__init__()
        n, wide = c.d_model, c.encoder_ffn_dim // 2
        self.vision_dim = self.text_dim = n
        self.embed_dim, self.num_heads = wide, c.encoder_attention_heads // 2
        self.head_dim = wide // self.num_heads
        self.scale = self.head_dim**-0.5
        self.vision_proj, self.text_proj = nn.Linear(n, wide), nn.Linear(n, wide)
        self.values_vision_proj, self.values_text_proj = nn.Linear(n, wide), nn.Linear(n, wide)
        self.out_vision_proj, self.out_text_proj = nn.Linear(wide, n), nn.Linear(wide, n)

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the image tokens `[B, N, C]` and the text tokens `[B, T, C]` read."""
        q, k = self.vision_proj(x), self.text_proj(text)
        return (
            self.out_vision_proj(attention(q, k, self.values_text_proj(text), self.num_heads)),
            self.out_text_proj(attention(k, q, self.values_vision_proj(x), self.num_heads)),
        )


class _Fusion(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layer_norm_vision = nn.LayerNorm(c.d_model, c.layer_norm_eps)
        self.layer_norm_text = nn.LayerNorm(c.d_model, c.layer_norm_eps)
        self.attn = BiAttention(c)
        self.vision_param = nn.Parameter(torch.zeros(c.d_model))
        self.text_param = nn.Parameter(torch.zeros(c.d_model))

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, text = self.layer_norm_vision(x), self.layer_norm_text(text)
        dx, dt = self.attn(x, text)
        return x + self.vision_param * dx, text + self.text_param * dt


class _Deformable(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.d_model
        self.self_attn = DeformableAttention(n, c.encoder_attention_heads, c.num_feature_levels, c.encoder_n_points)
        self.self_attn_layer_norm = nn.LayerNorm(n, c.layer_norm_eps)
        self.fc1, self.fc2 = nn.Linear(n, c.encoder_ffn_dim), nn.Linear(c.encoder_ffn_dim, n)
        self.final_layer_norm = nn.LayerNorm(n, c.layer_norm_eps)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, ref: torch.Tensor, shapes: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        x = self.self_attn_layer_norm(x + self.self_attn(x + pos, ref, x, shapes))
        return self.final_layer_norm(x + self.fc2(F.relu(self.fc1(x))))


class _EncoderLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.text_enhancer_layer = _TextEnhancer(c)
        self.fusion_layer = _Fusion(c)
        self.deformable_layer = _Deformable(c)


def _sines(x: torch.Tensor, n: int) -> torch.Tensor:
    """`n` interleaved sines and cosines `[..., n]` of each value, float32."""
    steps = torch.arange(0, n, 2, dtype=torch.float32, device=x.device)
    angle = x.float()[..., None] * (2 * math.pi) / 10000 ** (steps / n)
    return torch.stack((angle.sin(), angle.cos()), -1).flatten(-2)


def text_positions(ids: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The encodings `[..., C]` of the text tokens' position ids, in the width and dtype of `like`."""
    return to_run_dtype(_sines(ids, like.shape[-1]), like.dtype)


class _Encoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_EncoderLayer(c) for _ in range(c.encoder_layers))

    def forward(
        self, vision: Vision, text: torch.Tensor, mask: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The image and text tokens after the layers; `mask` `[B, T, T]`: which tokens each text token reads."""
        x, pos, shapes = vision
        ref, text_pos = cell_centres(shapes, x).expand(len(x), -1, -1, -1), text_positions(ids, text)
        for layer in self.layers:
            part: Any = layer
            x, text = part.fusion_layer(x, text)
            text = part.text_enhancer_layer(text, text_pos, mask[:, None])
            x = part.deformable_layer(x, pos, ref, shapes)
        return x, text


class Mlp(nn.Module):
    """Linear layers with ReLU between them."""

    def __init__(self, *sizes: int) -> None:
        """`sizes`: the widths."""
        super().__init__()
        self.layers = nn.ModuleList(map(nn.Linear, sizes, sizes[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


class _DecoderLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n, heads, eps = c.d_model, c.decoder_attention_heads, c.layer_norm_eps
        self.self_attn = _Attention(n, heads)
        self.self_attn_layer_norm = nn.LayerNorm(n, eps)
        self.encoder_attn_text = _Attention(n, heads)
        self.encoder_attn_text_layer_norm = nn.LayerNorm(n, eps)
        self.encoder_attn = DeformableAttention(n, heads, c.num_feature_levels, c.decoder_n_points)
        self.encoder_attn_layer_norm = nn.LayerNorm(n, eps)
        self.fc1, self.fc2 = nn.Linear(n, c.decoder_ffn_dim), nn.Linear(c.decoder_ffn_dim, n)
        self.final_layer_norm = nn.LayerNorm(n, eps)

    def forward(  # noqa: PLR0913, PLR0917 - the queries, their boxes and what they read
        self,
        y: torch.Tensor,
        pos: torch.Tensor,
        ref: torch.Tensor,
        x: torch.Tensor,
        shapes: Sequence[tuple[int, int]],
        text: torch.Tensor,
    ) -> torch.Tensor:
        q = y + pos
        y = self.self_attn_layer_norm(y + self.self_attn(q, q, y))
        y = self.encoder_attn_text_layer_norm(y + self.encoder_attn_text(y + pos, text, text))
        y = self.encoder_attn_layer_norm(y + self.encoder_attn(y + pos, ref[:, :, None], x, shapes))
        return self.final_layer_norm(y + self.fc2(F.relu(self.fc1(y))))


class _Bias(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))


class _Decoder(nn.Module):
    """`class_embed`: MM-Grounding-DINO's biases of the logits, else empty."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        n, count = c.d_model, c.decoder_layers
        self.layer_norm = nn.LayerNorm(n, c.layer_norm_eps)
        self.layers = nn.ModuleList(_DecoderLayer(c) for _ in range(count))
        self.reference_points_head = Mlp(2 * n, n, n)
        self.bbox_embed = nn.ModuleList(Mlp(n, n, n, 4) for _ in range(1 if c.decoder_bbox_embed_share else count))
        biased = c.model_type == "mm-grounding-dino"
        self.class_embed = nn.ModuleList(_Bias() for _ in range(count if biased else 0))

    def box_head(self, i: int) -> Mlp:
        """The box head behind layer `i`."""
        return self.bbox_embed[i % len(self.bbox_embed)]  # ty: ignore[invalid-return-type]

    def forward(
        self, y: torch.Tensor, ref: torch.Tensor, x: torch.Tensor, shapes: Sequence[tuple[int, int]], text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Queries `y` with the boxes `ref` -> the last layer's normed queries and the boxes that they refine."""
        for i, layer in enumerate(self.layers):
            if i:
                ref = (self.box_head(i - 1)(y) + torch.special.logit(ref, eps=1e-5)).sigmoid()
            cx, cy, sides = ref.split((1, 1, 2), -1)  # an index list would be a CPU tensor, which a CUDA graph refuses
            places = _sines(torch.cat((cy, cx, sides), -1), y.shape[-1] // 2).flatten(-2)
            pos = self.reference_points_head(to_run_dtype(places, y.dtype))
            y = layer(y, pos, ref, x, shapes, text)
        return self.layer_norm(y), ref


class _Model(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n, eps = c.d_model, c.layer_norm_eps
        self.num_queries, self.temperature = c.num_queries, float(c.positional_embedding_temperature)
        self.backbone = _Backbone(c.backbone_config)
        widths = list(self.backbone.conv_encoder.model.widths.values())
        extra = c.num_feature_levels - len(widths)
        projections = [nn.Conv2d(w, n, 1) for w in widths]
        projections += [nn.Conv2d(n if i else widths[-1], n, 3, 2, 1) for i in range(extra)]
        self.input_proj_vision = nn.ModuleList(nn.Sequential(p, nn.GroupNorm(32, n)) for p in projections)
        self.text_backbone = Bert(c.text_config)
        self.text_projection = nn.Linear(c.text_config.hidden_size, n)
        self.query_position_embeddings = nn.Embedding(c.num_queries, n)
        self.encoder = _Encoder(c)
        self.decoder = _Decoder(c)
        self.level_embed = nn.Parameter(torch.zeros(c.num_feature_levels, n))
        self.enc_output = nn.Linear(n, n)
        self.enc_output_norm = nn.LayerNorm(n, eps)
        self.encoder_output_bbox_embed = Mlp(n, n, n, 4)

    def positions(self, shapes: Sequence[tuple[int, int]], like: torch.Tensor) -> torch.Tensor:
        """The sine encodings `[N, C]` of the levels' cells, in the dtype of `like`."""
        n = self.level_embed.shape[1]
        tables = (detr_position(h, w, n, like.device, self.temperature)[0] for h, w in shapes)
        return torch.cat([to_run_dtype(t, like.dtype) + e for t, e in zip(tables, self.level_embed, strict=True)])

    def visual(self, x: torch.Tensor) -> Vision:
        """The pyramid of the normalised images `[B, 3, H, W]`."""
        maps = self.backbone.conv_encoder.model(x)
        levels: list[torch.Tensor] = []
        for i, project in enumerate(self.input_proj_vision):
            levels.append(project(maps[i] if i < len(maps) else maps[-1] if i == len(maps) else levels[-1]))
        shapes = [(int(y.shape[2]), int(y.shape[3])) for y in levels]
        tokens = torch.cat([y.flatten(2).transpose(1, 2) for y in levels], 1)
        return Vision(tokens, self.positions(shapes, tokens), shapes)

    def condition(
        self, vision: Vision, text: torch.Tensor, mask: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The queries `[B, Q, C]`, the boxes that they refine and the text tokens `[B, T, C]` behind the encoder."""
        x, text = self.encoder(vision, text, mask, ids)
        boxes, valid = _cells(vision.shapes, x.device)
        obj = self.enc_output_norm(self.enc_output(x * valid.to(x.dtype)))
        top = (obj @ text.transpose(-1, -2)).amax(-1).topk(self.num_queries)[1][..., None]  # a bias changes no order
        delta = self.encoder_output_bbox_embed(obj.gather(1, top.expand(-1, -1, obj.shape[-1])))
        ref = (delta + to_run_dtype(boxes, x.dtype)[top[..., 0]]).sigmoid()
        y = self.query_position_embeddings.weight.expand(len(x), -1, -1)
        return *self.decoder(y, ref, x, vision.shapes, text), text


def _cells(shapes: Sequence[tuple[int, int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The logits `[N, 4]` of a box per cell (centre, size), float32, and whether it is clear of the border `[N, 1]`.

    The boxes of the others are infinite, their tokens become zeros.
    """
    like = torch.empty(0, device=device)
    centres = cell_centres(shapes, like)[0, :, 0]
    sides = torch.cat([like.new_full((h * w, 2), 0.05 * 2.0**i) for i, (h, w) in enumerate(shapes)])
    boxes = torch.cat((centres, sides), 1)
    valid = ((boxes > 0.01) & (boxes < 0.99)).all(-1, keepdim=True)  # noqa: PLR2004 - of the image
    return torch.log(boxes / (1 - boxes)).masked_fill(~valid, math.inf), valid


class GroundingDino(Network):
    """transformers' `GroundingDinoForObjectDetection` and `MMGroundingDinoForObjectDetection`."""

    DEFAULTS = MappingProxyType({
        "backbone_config": swin.DEFAULTS, "text_config": _BERT, "d_model": 256, "num_queries": 900,
        "num_feature_levels": 4, "encoder_layers": 6, "encoder_ffn_dim": 2048, "encoder_attention_heads": 8,
        "encoder_n_points": 4, "decoder_layers": 6, "decoder_ffn_dim": 2048, "decoder_attention_heads": 8,
        "decoder_n_points": 4, "max_text_len": 256, "positional_embedding_temperature": 20, "layer_norm_eps": 1e-5,
        "decoder_bbox_embed_share": True, "activation_function": "relu", "position_embedding_type": "sine",
        "two_stage": True, "two_stage_bbox_embed_share": False, "embedding_init_target": True, "query_dim": 4,
    })  # fmt: skip
    RENAMES = (
        *swin.renames("model.backbone.conv_encoder.model"),
        (r"^(bbox|class)_embed\.", r"model.decoder.\1_embed."),  # stored under one of the names or both
    )
    UNUSED = ("model.encoder_output_class_embed.", "model.text_backbone.embeddings.position_ids")

    def __init__(self, config: Config) -> None:
        """Create the network."""
        super().__init__()
        fixed = {
            "activation_function": "relu", "position_embedding_type": "sine", "two_stage": True, "query_dim": 4,
            "two_stage_bbox_embed_share": False, "embedding_init_target": True,
        }  # fmt: skip
        if other := {k: getattr(config, k) for k, v in fixed.items() if getattr(config, k) != v}:
            msg = f"Grounding DINO with {other} is not supported"
            raise ValueError(msg)
        self.config = config
        self.model = _Model(config)
