"""LW-DETR's network under transformers' names, which the checkpoints use (inference with one query group)."""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.deformable import DeformableAttention
from fastforks.shared.hf_net import Network, activation, attention

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.shared.hf_net import Config

_WIDE = 512  # wider ViT features are halved before they are upsampled


class _ViTAttention(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_size
        self.num_attention_heads, self.head_dim = c.num_attention_heads, n // c.num_attention_heads
        self.q_proj = nn.Linear(n, n, bias=c.qkv_bias)
        self.k_proj = nn.Linear(n, n, bias=False)
        self.v_proj = nn.Linear(n, n, bias=c.qkv_bias)
        self.o_proj = nn.Linear(n, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(attention(self.q_proj(x), self.k_proj(x), self.v_proj(x), self.num_attention_heads))


class _ViTMlp(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        hidden = int(c.hidden_size * c.mlp_ratio)
        self.fc1 = nn.Linear(c.hidden_size, hidden)
        self.act = activation(c.hidden_act)
        self.fc2 = nn.Linear(hidden, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _ViTLayer(nn.Module):
    """A pre-norm layer on `[B * windows, N, C]`; a layer without `window` attends across the image's windows."""

    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        n = c.hidden_size
        self.attention = _ViTAttention(c)
        self.intermediate = _ViTMlp(c)
        self.layernorm_before = nn.LayerNorm(n, eps=c.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(n, eps=c.layer_norm_eps)
        self.gamma_1, self.gamma_2 = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.window, self.num_windows = i in c.window_block_indices, c.num_windows

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layernorm_before(x)
        if not self.window:
            y = y.reshape(len(x) // self.num_windows, -1, x.shape[-1])
        x = x + (self.attention(y) * self.gamma_1).reshape(x.shape)
        return x + self.intermediate(self.layernorm_after(x)) * self.gamma_2


class _ViTEmbeddings(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_size
        self.position_embeddings = nn.Parameter(torch.zeros(1, (c.pretrain_image_size // c.patch_size) ** 2 + 1, n))
        self.projection = nn.Conv2d(c.num_channels, n, c.patch_size, c.patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The patch tokens `[B, H, W, C]`, the position table resized to them."""
        x = self.projection(x).permute(0, 2, 3, 1)
        pos = self.position_embeddings[:, 1:]  # without the class token's
        size = math.isqrt(pos.shape[1])
        pos = pos.reshape(1, size, size, -1)
        if torch.jit.is_tracing() or pos.shape[1:3] != x.shape[1:3]:
            pos = F.interpolate(pos.permute(0, 3, 1, 2), x.shape[1:3], mode="bicubic", align_corners=False)
            pos = pos.permute(0, 2, 3, 1)
        return x + pos


class _ViTEncoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layer = nn.ModuleList(_ViTLayer(c, i) for i in range(c.num_hidden_layers))


class _ViT(nn.Module):
    """The windowed ViT; the maps after the layers `out_indices`, counted from 1."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.out, self.side = tuple(c.out_indices), math.isqrt(c.num_windows)
        self.embeddings = _ViTEmbeddings(c)
        self.encoder = _ViTEncoder(c)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.embeddings(x)
        b, height, width, c = x.shape
        s, h, w = self.side, height // self.side, width // self.side
        x = x.reshape(b, s, h, s, w, c).permute(0, 1, 3, 2, 4, 5).reshape(b * s * s, h * w, c)
        maps = []
        for i, layer in enumerate(self.encoder.layer, 1):
            x = layer(x)
            if i in self.out:
                y = x.reshape(b, s, s, h, w, c).permute(0, 5, 1, 3, 2, 4)
                maps.append(y.reshape(b, c, height, width))
        return maps


class _ConvNorm(nn.Module):
    def __init__(self, c: Config, channels: tuple[int, int], kernel: int, stride: int = 1, act: str = "") -> None:
        super().__init__()
        self.conv = nn.Conv2d(*channels, kernel, stride, padding=kernel // 2, bias=False)
        self.norm = nn.BatchNorm2d(channels[1], c.batch_norm_eps)
        self.activation = activation(act or c.activation_function)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(x)))


class _RepVgg(nn.Module):
    def __init__(self, c: Config, n: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = _ConvNorm(c, (n, n), 3), _ConvNorm(c, (n, n), 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class _C2f(nn.Module):
    def __init__(self, c: Config, channels: int) -> None:
        super().__init__()
        n = self.hidden_channels = int(c.d_model * c.hidden_expansion)
        self.conv1 = _ConvNorm(c, (channels, 2 * n), 1)
        self.conv2 = _ConvNorm(c, ((2 + c.c2f_num_blocks) * n, c.d_model), 1)
        self.bottlenecks = nn.ModuleList(_RepVgg(c, n) for _ in range(c.c2f_num_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = list(self.conv1(x).split(self.hidden_channels, 1))
        x = maps[-1].contiguous()  # MPS convolves a slice wrongly
        for block in self.bottlenecks:
            x = block(x)
            maps.append(x)
        return self.conv2(torch.cat(maps, 1))


class _LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-method-override]
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _Sampling(nn.Module):
    """A feature map at `scale` times its size."""

    def __init__(self, c: Config, n: int, scale: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        self.channels = n
        if scale == 2:  # noqa: PLR2004 - upsampling
            if n > _WIDE:
                layers.append(_ConvNorm(c, (n, n // 2), 1, act="relu"))
                n //= 2
            layers.append(nn.ConvTranspose2d(n, n // 2, 2, 2))
            self.channels = n // 2
        elif scale == 0.5:  # noqa: PLR2004 - downsampling
            layers.append(_ConvNorm(c, (n, n), 3, 2, act="relu"))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _Scale(nn.Module):
    def __init__(self, c: Config, scale: float) -> None:
        super().__init__()
        vit = c.backbone_config
        layers = [_Sampling(c, vit.hidden_size, scale) for _ in vit.out_indices]
        self.sampling_layers = nn.ModuleList(layers)
        self.projector_layer = _C2f(c, sum(m.channels for m in layers))
        self.layer_norm = _LayerNorm2d(c.d_model, eps=1e-6)

    def forward(self, maps: Sequence[torch.Tensor]) -> torch.Tensor:
        x = torch.cat([layer(m) for layer, m in zip(self.sampling_layers, maps, strict=True)], 1)
        return self.layer_norm(self.projector_layer(x))


class _Projector(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.scale_layers = nn.ModuleList(_Scale(c, s) for s in c.projector_scale_factors)

    def forward(self, maps: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return [layer(maps) for layer in self.scale_layers]


class _Backbone(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.backbone = _ViT(c.backbone_config)
        self.projector = _Projector(c)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.projector(self.backbone(x))


class _SelfAttention(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n, bias, self.heads = c.d_model, c.attention_bias, c.decoder_self_attention_heads
        self.q_proj, self.k_proj = nn.Linear(n, n, bias=bias), nn.Linear(n, n, bias=bias)
        self.v_proj, self.o_proj = nn.Linear(n, n, bias=bias), nn.Linear(n, n, bias=bias)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        y = x + pos
        return self.o_proj(attention(self.q_proj(y), self.k_proj(y), self.v_proj(x), self.heads))


class _Ffn(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.activation_fn = activation(c.decoder_activation_function)
        self.fc1, self.fc2 = nn.Linear(c.d_model, c.decoder_ffn_dim), nn.Linear(c.decoder_ffn_dim, c.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.activation_fn(self.fc1(x)))


class _DecoderLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.self_attn = _SelfAttention(c)
        self.self_attn_layer_norm = nn.LayerNorm(c.d_model)
        self.cross_attn = DeformableAttention(
            c.d_model, c.decoder_cross_attention_heads, len(c.projector_scale_factors), c.decoder_n_points
        )
        self.cross_attn_layer_norm = nn.LayerNorm(c.d_model)
        self.mlp = _Ffn(c)
        self.layer_norm = nn.LayerNorm(c.d_model)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, ref: torch.Tensor, memory: torch.Tensor, shapes: list[tuple[int, int]]
    ) -> torch.Tensor:
        x = self.self_attn_layer_norm(x + self.self_attn(x, pos))
        x = self.cross_attn_layer_norm(x + self.cross_attn(x + pos, ref, memory, shapes))
        return self.layer_norm(self.mlp(x))


class _Mlp(nn.Module):
    """Linear layers with ReLU between them."""

    def __init__(self, *sizes: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(map(nn.Linear, sizes, sizes[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


def _sine(x: torch.Tensor, n: int) -> torch.Tensor:
    """Each of the box coordinates `[..., 4]` as `n` sines and cosines, y before x."""
    freq = 10000 ** (2 * torch.div(torch.arange(n, dtype=torch.float32, device=x.device), 2, rounding_mode="floor") / n)
    cx, cy, w, h = (v[..., None] * (2 * math.pi) / freq for v in x.unbind(-1))
    out = [torch.stack((v[..., 0::2].sin(), v[..., 1::2].cos()), -1).flatten(-2) for v in (cy, cx, w, h)]
    return torch.cat(out, -1).to(x.dtype)


class _Decoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = self.d_model = c.d_model
        self.layers = nn.ModuleList(_DecoderLayer(c) for _ in range(c.decoder_layers))
        self.layernorm = nn.LayerNorm(n)
        self.ref_point_head = _Mlp(2 * n, n, n)

    def forward(
        self, x: torch.Tensor, ref: torch.Tensor, memory: torch.Tensor, shapes: list[tuple[int, int]]
    ) -> torch.Tensor:
        """The last layer's queries; `ref` `[B, Q, 4]` are their boxes in every layer."""
        pos = self.ref_point_head(_sine(ref, self.d_model // 2))
        for layer in self.layers:
            x = layer(x, pos, ref[:, :, None], memory, shapes)
        return self.layernorm(x)


class _Model(nn.Module):
    """`enc_*` has a head per query group; the others than the first only train."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        n, queries = c.d_model, c.num_queries * c.group_detr
        self.num_queries = c.num_queries
        self.backbone = _Backbone(c)
        self.reference_point_embed = nn.Embedding(queries, 4)
        self.query_feat = nn.Embedding(queries, n)
        self.decoder = _Decoder(c)
        self.enc_output = nn.ModuleList([nn.Linear(n, n)])
        self.enc_output_norm = nn.ModuleList([nn.LayerNorm(n)])
        self.enc_out_bbox_embed = nn.ModuleList([_Mlp(n, n, n, 4)])
        self.enc_out_class_embed = nn.ModuleList([nn.Linear(n, c.num_labels)])


class LwDetr(Network):
    """The windowed ViT, its projector, the decoder and the heads."""

    DEFAULTS = MappingProxyType(
        {
            "hidden_expansion": 0.5,
            "c2f_num_blocks": 3,
            "activation_function": "silu",
            "batch_norm_eps": 1e-5,
            "decoder_activation_function": "relu",
            "attention_bias": True,
            "group_detr": 13,
        }
    )
    _ATTENTION = r"^(model\.backbone\.backbone\.encoder\.layer\.\d+\.attention)\."
    RENAMES = (
        (_ATTENTION + r"attention\.(q|k|v)(?:uery|ey|alue)\.", r"\1.\2_proj."),
        (_ATTENTION + r"output\.", r"\1.o_proj."),
    )
    UNUSED = ("model.enc_out",)

    def __init__(self, config: Config) -> None:  # noqa: D107
        super().__init__()
        self.config = config
        self.model = _Model(config)
        self.class_embed = nn.Linear(config.d_model, config.num_labels)
        self.bbox_embed = _Mlp(config.d_model, config.d_model, config.d_model, 4)
