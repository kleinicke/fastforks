"""Sapiens2 normal network (Sapiens2 ViT + `NormalHead`) with the state-dict names of the released safetensors.

Ported from facebookresearch/sapiens2 (`sapiens/backbones/standalone/sapiens2.py`,
`sapiens/dense/src/models/heads/normal_head.py`; Sapiens2 License, see LICENSE):

- backbone: the segmentation family's `Backbone` (`fastforks.segmentation.models.sapiens2.net`, the same Sapiens2
  ViT with `out_type="featmap"`)
- decode head: a 3 x 3 conv + InstanceNorm + SiLU, 4 x (3 x 3 conv to 4 x the width + PixelShuffle(2) + InstanceNorm +
  SiLU), 3 x (3 x 3 conv + InstanceNorm + SiLU), a 1 x 1 conv to 3 channels; InstanceNorm without affine parameters
  (eps 1e-5)

Normals (not unit length) come out at the input size (16x upsampling of the 1/16 tokens).
"""

from __future__ import annotations

import torch
from torch import nn

from fastforks.segmentation.models.sapiens2.net import Backbone, rope_tables
from fastforks.segmentation.models.sapiens2.params import EXTRA_TOKENS, RMS_EPS

from .params import IN_EPS, SHUFFLE, Arch

__all__ = ["EXTRA_TOKENS", "IN_EPS", "RMS_EPS", "Sapiens2", "rope_tables"]

KERNEL = 3  # fixed: NormalHead conv kernel (padding 1)


def _norm_act(ch: int) -> list[nn.Module]:
    return [nn.InstanceNorm2d(ch, eps=IN_EPS), nn.SiLU()]  # no affine, no running stats


def _conv(i: int, o: int) -> nn.Conv2d:
    return nn.Conv2d(i, o, KERNEL, padding=KERNEL // 2)


class DecodeHead(nn.Module):
    """Upstream `NormalHead`: input conv, upsampling blocks, convs, `conv_normal` (Sequential indices as upstream)."""

    def __init__(self, a: Arch) -> None:
        """Layers of the card's widths."""
        super().__init__()
        c = a.embed_dim
        ins = (c, *a.upsample[:-1])
        self.ups: list[nn.Conv2d] = [  # typed views of the Sequentials (not registered twice)
            _conv(i, o * SHUFFLE * SHUFFLE) for i, o in zip(ins, a.upsample, strict=True)
        ]
        ins = (a.upsample[-1], *a.convs[:-1])
        self.convs: list[nn.Conv2d] = [_conv(i, o) for i, o in zip(ins, a.convs, strict=True)]
        self.input_conv = nn.Sequential(_conv(c, c), *_norm_act(c))
        self.upsample_blocks = nn.Sequential(
            *(
                nn.Sequential(u, nn.PixelShuffle(SHUFFLE), *_norm_act(o))
                for u, o in zip(self.ups, a.upsample, strict=True)
            )
        )
        self.conv_layers = nn.Sequential(*(m for v in self.convs for m in (v, *_norm_act(v.out_channels))))
        self.conv_normal = nn.Conv2d(a.convs[-1], 3, 1)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """Feature map -> normals (not unit length) at 16 x its size."""
        return self.conv_normal(self.conv_layers(self.upsample_blocks(self.input_conv(f))))


class Sapiens2(nn.Module):
    """Upstream `NormalEstimator` (same state-dict names)."""

    def __init__(self, a: Arch) -> None:
        """Untrained network of shape `a`."""
        super().__init__()
        self.backbone: Backbone = Backbone(a)
        self.decode_head: DecodeHead = DecodeHead(a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised `[B, 3, H, W]` (multiples of 16) -> normals `[B, 3, H, W]` (upstream's frame, not unit length)."""
        return self.decode_head(self.backbone(x))
