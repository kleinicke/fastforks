"""The CLIP and SigLIP networks; CLIPSeg and OWLv2 contain the same towers.

`Clip` / `Siglip` give the pooled image and text features (before the L2 norm). transformers' names, its misspelt
`pre_layrnorm` included.
"""

from __future__ import annotations

from types import MappingProxyType

import torch
from torch import nn

from fastforks.shared.hf_net import Network

from . import Config, activation, attention

_BASE = {"num_hidden_layers": 12, "layer_norm_eps": 1e-5, "hidden_act": "quick_gelu"}
TEXT = {
    **_BASE, "hidden_size": 512, "intermediate_size": 2048, "num_attention_heads": 8, "vocab_size": 49408,
    "max_position_embeddings": 77,
}  # fmt: skip
VISION = {
    **_BASE, "hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12, "image_size": 224,
    "patch_size": 32, "num_channels": 3,
}  # fmt: skip
_SIGLIP = {"hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12, "layer_norm_eps": 1e-6,
           "hidden_act": "gelu_pytorch_tanh"}  # fmt: skip


class Attention(nn.Module):
    """Self-attention with biases."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.num_heads = c.num_attention_heads
        self.head_dim = c.hidden_size // c.num_attention_heads
        self.scale = self.head_dim**-0.5
        self.k_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.v_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.q_proj = nn.Linear(c.hidden_size, c.hidden_size)
        self.out_proj = nn.Linear(c.hidden_size, c.hidden_size)

    def forward(self, x: torch.Tensor, *, causal: bool) -> torch.Tensor:  # noqa: D102
        return self.out_proj(attention(self.q_proj(x), self.k_proj(x), self.v_proj(x), self.num_heads, causal=causal))


class Mlp(nn.Module):
    """Two linear layers."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.activation_fn = activation(c.hidden_act)
        self.fc1 = nn.Linear(c.hidden_size, c.intermediate_size)
        self.fc2 = nn.Linear(c.intermediate_size, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.fc2(self.activation_fn(self.fc1(x)))


class Layer(nn.Module):
    """A pre-norm transformer layer."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.self_attn = Attention(c)
        self.layer_norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = Mlp(c)
        self.layer_norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:  # noqa: D102
        x = x + self.self_attn(self.layer_norm1(x), causal=causal)
        return x + self.mlp(self.layer_norm2(x))


class Encoder(nn.Module):
    """The layers of a tower."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.num_hidden_layers))

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:  # noqa: D102
        for layer in self.layers:
            x = layer(x, causal=causal)
        return x


class TextEmbeddings(nn.Module):
    """Token and position tables."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.token_embedding = nn.Embedding(c.vocab_size, c.hidden_size)
        self.position_embedding = nn.Embedding(c.max_position_embeddings, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds the positions to the token embeddings `[B, N, C]`."""
        return x + self.position_embedding.weight[: x.shape[1]]


class TextTower(nn.Module):
    """CLIP's causal text encoder: the state of each text's end token, its largest id."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.embeddings = TextEmbeddings(c)
        self.encoder = Encoder(c)
        self.final_layer_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.encoder(self.embeddings(self.embeddings.token_embedding(ids)), causal=True)
        return self.final_layer_norm(x)[torch.arange(len(x), device=x.device), ids.to(torch.int).argmax(-1)]


class VisionEmbeddings(nn.Module):
    """Patch embedding, class token and position table."""

    def __init__(self, c: Config) -> None:  # noqa: D107
        super().__init__()
        self.patch_size = c.patch_size
        self.class_embedding = nn.Parameter(torch.zeros(c.hidden_size))
        self.patch_embedding = nn.Conv2d(c.num_channels, c.hidden_size, c.patch_size, c.patch_size, bias=False)
        self.position_embedding = nn.Embedding((c.image_size // c.patch_size) ** 2 + 1, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.patch_embedding(x).flatten(2).transpose(1, 2)
        return torch.cat([self.class_embedding.expand(len(x), 1, -1), x], 1) + self.position_embedding.weight


class VisionTower(nn.Module):
    """CLIP's image encoder: the normed state of the class token."""

    def __init__(self, c: Config, pre_norm: str = "pre_layrnorm") -> None:
        """`pre_norm`: the name of the norm before the layers."""
        super().__init__()
        self.embeddings = VisionEmbeddings(c)
        self.pre_norm = pre_norm
        self.add_module(pre_norm, nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps))
        self.encoder = Encoder(c)
        self.post_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.encoder(getattr(self, self.pre_norm)(self.embeddings(x)))
        return self.post_layernorm(x[:, 0])


class Clip(Network):
    """Both towers of CLIP with their projections."""

    DEFAULTS = MappingProxyType({"projection_dim": 512, "text_config": TEXT, "vision_config": VISION})
    UNUSED = ("text_model.embeddings.position_ids", "vision_model.embeddings.position_ids")

    def __init__(self, config: Config, pre_norm: str = "pre_layrnorm") -> None:
        """`pre_norm`: as `VisionTower`'s."""
        super().__init__()
        self.config, text, vision = config, config.text_config, config.vision_config
        self.text_model = TextTower(text)
        self.vision_model = VisionTower(vision, pre_norm)
        self.visual_projection = nn.Linear(vision.hidden_size, config.projection_dim, bias=False)
        self.text_projection = nn.Linear(text.hidden_size, config.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.zeros(()))

    def image_features(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.visual_projection(self.vision_model(x))

    def text_features(self, ids: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.text_projection(self.text_model(ids))


class _SiglipText(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.embeddings = TextEmbeddings(c)
        self.encoder = Encoder(c)
        self.final_layer_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.head = nn.Linear(c.hidden_size, c.projection_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Token embeddings `[B, N, C]` -> the last position's feature."""
        return self.head(self.final_layer_norm(self.encoder(self.embeddings(x)))[:, -1])


class _SiglipVisionEmbeddings(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv2d(c.num_channels, c.hidden_size, c.patch_size, c.patch_size)
        self.position_embedding = nn.Embedding((c.image_size // c.patch_size) ** 2, c.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_embedding(x).flatten(2).transpose(1, 2) + self.position_embedding.weight


class _SiglipPool(nn.Module):
    """Attention pooling with one learned query."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, c.hidden_size))
        self.attention = nn.MultiheadAttention(c.hidden_size, c.num_attention_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = Mlp(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attention(self.probe.repeat(len(x), 1, 1), x, x)[0]
        return (x + self.mlp(self.layernorm(x)))[:, 0]


class _SiglipVision(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.embeddings = _SiglipVisionEmbeddings(c)
        self.encoder = Encoder(c)
        self.post_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.head = _SiglipPool(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.post_layernorm(self.encoder(self.embeddings(x))))


class Siglip(Network):
    """Both towers of SigLIP and of SigLIP 2 at fixed sizes; its texts are not causal."""

    DEFAULTS = MappingProxyType({
        "text_config": {**TEXT, **_SIGLIP, "max_position_embeddings": 64, "vocab_size": 32000, "projection_size": 768},
        "vision_config": {**VISION, **_SIGLIP, "patch_size": 16},
    })  # fmt: skip
    UNUSED = Clip.UNUSED

    def __init__(self, config: Config) -> None:  # noqa: D107
        super().__init__()
        self.config = config
        self.text_model = _SiglipText(config.text_config)
        self.vision_model = _SiglipVision(config.vision_config)
        self.logit_scale = nn.Parameter(torch.zeros(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def image_features(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.vision_model(x)
