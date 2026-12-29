"""Florence-2 under transformers' names, which the checkpoints use: DaViT, the projector and BART's weights.

`Florence2.vision` is the image tower with the projector. BART runs in `encoder.py` and `decoder.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.hf_net import Network

if TYPE_CHECKING:
    from fastforks.shared.hf_net import Config


class _Mlp(nn.Module):
    def __init__(self, n: int, hidden: int) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(n, hidden), nn.Linear(hidden, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Embed(nn.Module):
    """The strided convolution before a stage."""

    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        n_in, n = (c.in_channels, *c.embed_dim)[i : i + 2]
        self.conv = nn.Conv2d(n_in, n, c.patch_size[i], c.patch_stride[i], c.patch_padding[i])
        self.first = c.patch_prenorm[i]  # the norm
        self.norm = nn.LayerNorm(n_in if self.first else n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.first:
            x = self.conv(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.conv(x) if self.first else x


class _WindowAttention(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        n = c.embed_dim[i]
        self.window_size, self.num_heads = c.window_size, c.num_heads[i]
        self.scale = (n // self.num_heads) ** -0.5
        self.qkv, self.proj = nn.Linear(n, 3 * n, bias=c.qkv_bias), nn.Linear(n, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The attention in windows of a `[B, H, W, C]` map."""
        _, h, w, c = x.shape
        s = self.window_size
        x = F.pad(x, (0, 0, 0, -w % s, 0, -h % s))
        _, padded_h, padded_w, _ = x.shape
        x = x.view(-1, padded_h // s, s, padded_w // s, s, c).transpose(2, 3).reshape(-1, s * s, c)
        q, k, v = self.qkv(x).view(-1, s * s, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = self.proj(F.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2).reshape(-1, s * s, c))
        x = x.view(-1, padded_h // s, padded_w // s, s, s, c).transpose(2, 3).reshape(-1, padded_h, padded_w, c)
        return x[:, :h, :w]


class _ChannelAttention(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        n = c.embed_dim[i]
        self.groups = c.num_groups[i]
        self.qkv, self.proj = nn.Linear(n, 3 * n, bias=c.qkv_bias), nn.Linear(n, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The attention between the channels of each group of a `[B, H, W, C]` map."""
        b, h, w, c = x.shape
        q, k, v = self.qkv(x).view(b, h * w, 3, self.groups, c // self.groups).permute(2, 0, 3, 4, 1).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, scale=(h * w) ** -0.5)
        return self.proj(y.permute(0, 3, 1, 2).reshape(x.shape))


class _Block(nn.Module):
    """Depthwise convolution and attention, depthwise convolution and MLP, on `[B, C, H, W]` maps."""

    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        n = c.embed_dim[i]
        self.conv1, self.conv2 = (nn.Conv2d(n, n, 3, padding=1, groups=n) for _ in range(2))
        self.norm1, self.norm2 = nn.LayerNorm(n), nn.LayerNorm(n)
        self.ffn = _Mlp(n, int(n * c.mlp_ratio))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (self.conv1(x) + x).permute(0, 2, 3, 1)
        x = (x + self.attention(self.norm1(x))).permute(0, 3, 1, 2)
        x = (self.conv2(x) + x).permute(0, 2, 3, 1)
        return (x + self.ffn(self.norm2(x))).permute(0, 3, 1, 2)


class _SpatialBlock(_Block):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__(c, i)
        self.window_attn = _WindowAttention(c, i)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        return self.window_attn(x)


class _ChannelBlock(_Block):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__(c, i)
        self.channel_attn = _ChannelAttention(c, i)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        return self.channel_attn(x)


class _Pair(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        self.spatial_block, self.channel_block = _SpatialBlock(c, i), _ChannelBlock(c, i)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.channel_block(self.spatial_block(x))


class _Tower(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.convs = nn.ModuleList(_Embed(c, i) for i in range(len(c.depths)))
        self.blocks = nn.ModuleList(nn.Sequential(*(_Pair(c, i) for _ in range(n))) for i, n in enumerate(c.depths))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv, stage in zip(self.convs, self.blocks, strict=True):
            x = stage(conv(x))
        return x


class _Positions(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n, half = c.embed_dim[-1], c.embed_dim[-1] // 2
        self.row_embeddings = nn.Embedding(c.max_position_embeddings, half)
        self.column_embeddings = nn.Embedding(c.max_position_embeddings, n - half)

    def forward(self, h: int, w: int) -> torch.Tensor:
        """`[H, W, C]`."""
        x, y = self.column_embeddings.weight[:w], self.row_embeddings.weight[:h]
        return torch.cat([x[None].expand(h, -1, -1), y[:, None].expand(-1, w, -1)], -1)


class _Frames(nn.Module):
    """The encodings of a video's frames; an image has the first."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.register_buffer("pos_idx_to_embed", torch.empty(c.max_temporal_embeddings, c.embed_dim[-1]))


class _Projector(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.image_projection = nn.Linear(c.embed_dim[-1], c.projection_dim, bias=False)
        self.image_proj_norm = nn.LayerNorm(c.projection_dim)
        self.image_position_embed = _Positions(c)
        self.visual_temporal_embed = _Frames(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """A `[B, C, H, W]` map -> its mean and its cells as tokens `[B, 1 + H * W, projection]`."""
        x = x.permute(0, 2, 3, 1) + self.image_position_embed(*x.shape[2:])
        x = x.flatten(1, 2) + self.visual_temporal_embed.pos_idx_to_embed[0]  # ty: ignore[not-subscriptable]
        return self.image_proj_norm(self.image_projection(torch.cat([x.mean(1, keepdim=True), x], 1)))


class _Attention(nn.Module):
    def __init__(self, n: int, heads: int) -> None:
        super().__init__()
        self.num_heads, self.head_dim = heads, n // heads
        self.scaling = self.head_dim**-0.5
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(n, n) for _ in range(4))


class _Layer(nn.Module):
    def __init__(self, c: Config, *, decoder: bool) -> None:
        super().__init__()
        n = c.d_model
        heads, hidden = (
            (c.decoder_attention_heads, c.decoder_ffn_dim)
            if decoder
            else (c.encoder_attention_heads, c.encoder_ffn_dim)
        )
        self.self_attn, self.self_attn_layer_norm = _Attention(n, heads), nn.LayerNorm(n)
        if decoder:
            self.encoder_attn, self.encoder_attn_layer_norm = _Attention(n, heads), nn.LayerNorm(n)
        self.fc1, self.fc2 = nn.Linear(n, hidden), nn.Linear(hidden, n)
        self.final_layer_norm = nn.LayerNorm(n)


class _WordPositions(nn.Embedding):
    offset = 2  # the first two rows are unused

    def __init__(self, c: Config) -> None:
        super().__init__(c.max_position_embeddings + self.offset, c.d_model)


class _Stack(nn.Module):
    def __init__(self, c: Config, *, decoder: bool) -> None:
        super().__init__()
        count = c.decoder_layers if decoder else c.encoder_layers
        self.embed_positions = _WordPositions(c)
        self.layernorm_embedding = nn.LayerNorm(c.d_model)
        self.layers = nn.ModuleList(_Layer(c, decoder=decoder) for _ in range(count))


class _Bart(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.shared = nn.Embedding(c.vocab_size, c.d_model)  # the words read and, transposed, those written
        self.encoder, self.decoder = _Stack(c, decoder=False), _Stack(c, decoder=True)


class _Model(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.vision_tower = _Tower(c.vision_config)
        self.multi_modal_projector = _Projector(c.vision_config)
        self.language_model = _Bart(c.text_config)


class Florence2(Network):
    """transformers' `Florence2ForConditionalGeneration`."""

    def __init__(self, config: Config) -> None:
        """Create the network."""
        super().__init__()
        self.config = config
        self.model = _Model(config)

    def vision(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised images `[B, 3, H, W]` -> their tokens for the text encoder."""
        return self.model.multi_modal_projector(self.model.vision_tower(x))
