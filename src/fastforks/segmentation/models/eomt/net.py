"""EoMT's modules (DINOv2 and DINOv3 backbones) under transformers' names, which the checkpoints use.

They hold the weights, RoPE and the heads; the forward pass of the layers is in `model.py`.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
from torch import nn

from fastforks.shared.hf_net import Network, activation

if TYPE_CHECKING:
    from fastforks.shared.hf_net import Config


class _PatchEmbeddings(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.projection = nn.Conv2d(c.num_channels, c.hidden_size, c.patch_size, c.patch_size)


class _Embeddings(nn.Module):
    def __init__(self, c: Config, *, rope: bool) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, c.hidden_size))
        self.register_tokens = nn.Parameter(torch.zeros(1, c.num_register_tokens, c.hidden_size))
        if rope:
            self.patch_embeddings: nn.Module = nn.Conv2d(c.num_channels, c.hidden_size, c.patch_size, c.patch_size)
        else:
            self.patch_embeddings = _PatchEmbeddings(c)
            self.position_embeddings = nn.Embedding((c.image_size // c.patch_size) ** 2, c.hidden_size)


class _Attention(nn.Module):
    def __init__(self, c: Config, *, rope: bool) -> None:
        super().__init__()
        n = c.hidden_size
        self.num_heads = c.num_attention_heads
        self.scale = (n // self.num_heads) ** -0.5
        self.k_proj = nn.Linear(n, n, bias=not rope or c.key_bias)
        self.v_proj = nn.Linear(n, n, bias=not rope or c.value_bias)
        self.q_proj = nn.Linear(n, n, bias=not rope or c.query_bias)
        self.add_module("o_proj" if rope else "out_proj", nn.Linear(n, n, bias=not rope or c.proj_bias))


class _LayerScale(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.zeros(n))


class _Mlp(nn.Module):
    def __init__(self, c: Config, *, rope: bool) -> None:
        super().__init__()
        n, hidden = c.hidden_size, c.intermediate_size if rope else int(c.hidden_size * c.mlp_ratio)
        bias = not rope or c.mlp_bias
        self.activation_fn = activation(c.hidden_act)
        names = ("up_proj", "down_proj") if rope else ("fc1", "fc2")
        self.add_module(names[0], nn.Linear(n, hidden, bias=bias))
        self.add_module(names[1], nn.Linear(hidden, n, bias=bias))


class _Layer(nn.Module):
    def __init__(self, c: Config, *, rope: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.attention = _Attention(c, rope=rope)
        self.layer_scale1 = _LayerScale(c.hidden_size)
        self.norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = _Mlp(c, rope=rope)
        self.layer_scale2 = _LayerScale(c.hidden_size)


class _ScaleLayer(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_size
        self.conv1 = nn.ConvTranspose2d(n, n, 2, 2)
        self.activation = activation(c.hidden_act)
        self.conv2 = nn.Conv2d(n, n, 3, padding=1, groups=n, bias=False)
        self.layernorm2d = nn.LayerNorm(n, eps=1e-6)


class _ScaleBlock(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.block = nn.ModuleList(_ScaleLayer(c) for _ in range(c.num_upscale_blocks))


class _MaskHead(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        n = c.hidden_size
        self.fc1, self.fc2, self.fc3 = nn.Linear(n, n), nn.Linear(n, n), nn.Linear(n, n)
        self.activation = activation(c.hidden_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.activation(self.fc2(self.activation(self.fc1(x)))))


class _Rope(nn.Module):
    """DINOv3's rotary embedding of the patch centres in [-1, 1]: cos and sin `[patches, head dim]`, float32."""

    inv_freq: torch.Tensor

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.patch_size = c.patch_size
        head = c.hidden_size // c.num_attention_heads
        freq = 1 / c.rope_theta ** torch.arange(0, 1, 4 / head, dtype=torch.float32)
        self.register_buffer("inv_freq", freq, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sides = (n // self.patch_size for n in x.shape[-2:])
        y, x = (torch.arange(0.5, n, dtype=torch.float32, device=x.device) / n for n in sides)
        at = 2.0 * torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).flatten(0, 1) - 1.0
        angles = (2 * math.pi * at[:, :, None] * self.inv_freq[None, None, :]).flatten(1, 2).tile(2)
        return angles.cos(), angles.sin()


class Eomt(Network):
    """EoMT on DINOv2 (learned positions, so one input size) or on DINOv3 (rotary positions)."""

    DEFAULTS = MappingProxyType({"num_channels": 3, "hidden_act": "gelu"})
    UNUSED = ("criterion.",)

    def __init__(self, config: Config) -> None:  # noqa: D107
        super().__init__()
        self.config = c = config
        rope = c.model_type == "eomt_dinov3"
        self.embeddings = _Embeddings(c, rope=rope)
        self.layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.query = nn.Embedding(c.num_queries, c.hidden_size)
        self.layers = nn.ModuleList(_Layer(c, rope=rope) for _ in range(c.num_hidden_layers))
        self.upscale_block = _ScaleBlock(c)
        self.mask_head = _MaskHead(c)
        self.class_predictor = nn.Linear(c.hidden_size, c.num_labels + 1)
        self.register_buffer("attn_mask_probs", torch.ones(c.num_blocks))
        if rope:
            self.rope_embeddings = _Rope(c)
