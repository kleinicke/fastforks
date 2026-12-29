"""OWLv2's network under transformers' names, which the checkpoints use; the image forward is in `model.py`."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
from torch import nn

from fastforks.shared.hf_net import Network, clip

if TYPE_CHECKING:
    from fastforks.shared.hf_net import Config


class _BoxHead(nn.Module):
    def __init__(self, width: int, out: int) -> None:
        super().__init__()
        self.dense0, self.dense1 = nn.Linear(width, width), nn.Linear(width, width)
        self.gelu = nn.GELU()
        self.dense2 = nn.Linear(width, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense2(self.gelu(self.dense1(self.gelu(self.dense0(x)))))


class _ClassHead(nn.Module):
    def __init__(self, width: int, out: int) -> None:
        super().__init__()
        self.dense0 = nn.Linear(width, out)
        self.logit_shift, self.logit_scale = nn.Linear(width, 1), nn.Linear(width, 1)


def _box_bias(n: int) -> torch.Tensor:
    """The logits `[n * n, 4]` of each patch's corner and size, which the predicted boxes are relative to."""
    at = torch.arange(1, n + 1, dtype=torch.float32) / n
    y, x = torch.meshgrid(at, at, indexing="ij")
    box = torch.stack((x, y, *(2 * [torch.full_like(x, 1.0 / n)])), -1).view(-1, 4)
    return torch.log(box + 1e-4) - torch.log1p(-box + 1e-4)


class Owlv2(Network):
    """The CLIP towers of OWLv2 with a class and a box head per patch."""

    DEFAULTS = MappingProxyType(
        {
            "projection_dim": 512,
            "text_config": {**clip.TEXT, "max_position_embeddings": 16},
            "vision_config": {**clip.VISION, "image_size": 960, "patch_size": 16},
        }
    )
    UNUSED = ("objectness_head.",)
    box_bias: torch.Tensor

    def __init__(self, config: Config) -> None:  # noqa: D107
        super().__init__()
        self.config, v = config, config.vision_config
        self.owlv2 = clip.Clip(config, "pre_layernorm")
        self.class_head = _ClassHead(v.hidden_size, config.text_config.hidden_size)
        self.box_head = _BoxHead(v.hidden_size, 4)
        self.layer_norm = nn.LayerNorm(v.hidden_size, eps=v.layer_norm_eps)
        self.register_buffer("box_bias", _box_bias(v.image_size // v.patch_size), persistent=False)
