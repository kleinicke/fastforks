"""SegFormer's modules under transformers' names (its v5 names; the checkpoints have older ones).

They only hold the weights: the forward passes are in `model.py`.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from torch import nn

from fastforks.shared.hf_net import Network

if TYPE_CHECKING:
    from fastforks.shared.hf_net import Config


class _Embed(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        k, width = c.patch_sizes[i], c.hidden_sizes[i]
        self.proj = nn.Conv2d(c.hidden_sizes[i - 1] if i else c.num_channels, width, k, c.strides[i], k // 2)
        self.layer_norm = nn.LayerNorm(width)


class _Reduction(nn.Module):
    def __init__(self, width: int, ratio: int) -> None:
        super().__init__()
        self.sequence_reduction = nn.Conv2d(width, width, ratio, ratio)
        self.layer_norm = nn.LayerNorm(width)


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int, ratio: int) -> None:
        super().__init__()
        self.num_attention_heads, self.head_dim = heads, width // heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.o_proj = nn.Linear(width, width)
        self.sequence_reduction_ratio = ratio
        if ratio > 1:
            self.sequence_reduction = _Reduction(width, ratio)


class _Depthwise(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(width, width, 3, 1, 1, groups=width)


class _Mlp(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.dwconv = _Depthwise(hidden)
        self.fc2 = nn.Linear(hidden, width)


class _Block(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        width = c.hidden_sizes[i]
        self.layernorm_before = nn.LayerNorm(width)
        self.attention = _Attention(width, c.num_attention_heads[i], c.sr_ratios[i])
        self.layernorm_after = nn.LayerNorm(width)
        self.mlp = _Mlp(width, int(width * c.mlp_ratios[i]))


class _Stage(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        self.patch_embeddings = _Embed(c, i)
        self.blocks = nn.ModuleList(_Block(c, i) for _ in range(c.depths[i]))
        self.layer_norm = nn.LayerNorm(c.hidden_sizes[i])


class _Encoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.stages = nn.ModuleList(_Stage(c, i) for i in range(c.num_encoder_blocks))


class _Projection(nn.Module):
    def __init__(self, width: int, out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(width, out)


class _Head(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.config, width = c, c.decoder_hidden_size
        self.linear_projections = nn.ModuleList(_Projection(w, width) for w in c.hidden_sizes)
        self.linear_fuse = nn.Conv2d(width * len(c.hidden_sizes), width, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(width)
        self.classifier = nn.Conv2d(width, c.num_labels, 1)


class Segformer(Network):
    """Mix Transformer encoder and all-MLP head."""

    DEFAULTS = MappingProxyType({"num_channels": 3, "num_encoder_blocks": 4})
    RENAMES = (
        (r"^segformer\.encoder\.patch_embeddings\.(\d+)\.", r"segformer.stages.\1.patch_embeddings."),
        (r"^segformer\.encoder\.block\.(\d+)\.(\d+)\.", r"segformer.stages.\1.blocks.\2."),
        (r"^segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm."),
        (r"\.layer_norm_1\.", ".layernorm_before."),
        (r"\.layer_norm_2\.", ".layernorm_after."),
        (r"\.attention\.self\.(q|k|v)(?:uery|ey|alue)\.", r".attention.\1_proj."),
        (r"\.attention\.self\.sr\.", ".attention.sequence_reduction.sequence_reduction."),
        (r"\.attention\.self\.layer_norm\.", ".attention.sequence_reduction.layer_norm."),
        (r"\.attention\.output\.dense\.", ".attention.o_proj."),
        (r"\.mlp\.dense([12])\.", r".mlp.fc\1."),
        (r"^decode_head\.linear_c\.", "decode_head.linear_projections."),
    )

    def __init__(self, config: Config) -> None:  # noqa: D107
        super().__init__()
        self.config = config
        self.segformer = _Encoder(config)
        self.decode_head = _Head(config)
