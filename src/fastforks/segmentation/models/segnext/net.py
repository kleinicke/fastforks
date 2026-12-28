# Copyright 2020 The MMSegmentation Authors (Apache-2.0, see LICENSE in this directory); condensed from
# mmsegmentation v1.2.2 (mmseg/models/decode_heads/ham_head.py) and mmcv 2.1.0 (ConvModule): inference only, the NMF
# start bases a fixed buffer instead of a fresh random draw per call, no mmcv / mmengine.
"""SegNeXt as plain PyTorch modules, state-dict compatible with the mmsegmentation checkpoints.

- `MSCAN` (`fastforks.shared.mscan`): the encoder, four stages of multi-scale convolutional attention blocks.
- `LightHamHead`: stages 2-4 resized to stride 8 and concatenated, a Hamburger block (non-negative matrix
  factorisation of the feature map into `R = 16` bases, 7 multiplicative update steps) and the classifier.

`EncoderDecoder(backbone, decode_head)` maps a normalised image (sides divisible by 32) to logits at 1/8 resolution.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.mscan import MSCAN, nmf

GROUPS = 32  # fixed: the configs' GroupNorm of the head
NMF_RANK = 16  # fixed: the configs' `MD_R`
NMF_SEED = 0  # fixed: seed of the start bases (upstream draws new ones on every call)
ARCHS = {  # the configs' embed_dims, mlp_ratios, depths, head channels
    "mscan-t": ((32, 64, 160, 256), (8, 8, 4, 4), (3, 3, 5, 2), 256),
    "mscan-s": ((64, 128, 320, 512), (8, 8, 4, 4), (2, 2, 4, 2), 256),
    "mscan-b": ((64, 128, 320, 512), (8, 8, 4, 4), (3, 3, 12, 3), 512),
    "mscan-l": ((64, 128, 320, 512), (8, 8, 4, 4), (3, 5, 27, 3), 1024),
}


class ConvModule(nn.Module):
    """Mmcv `ConvModule` as the head uses it: 1 x 1 conv, optional GroupNorm (then no conv bias), ReLU."""

    def __init__(self, c_in: int, c_out: int, *, norm: bool = True) -> None:
        """`c_in` -> `c_out` channels."""
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 1, bias=not norm)
        if norm:
            self.gn = nn.GroupNorm(GROUPS, c_out)
        self.norm = norm

    def forward(self, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
        """Conv [-> GroupNorm] [+ `res`] -> ReLU."""
        x = self.conv(x)
        if self.norm:
            x = self.gn(x)
        return F.relu(x if res is None else x + res)


class Hamburger(nn.Module):
    """`ham_out(nmf(ham_in(x)), x)`.

    `bases` holds the NMF start bases (uniform in `[0, 1)`, unit-norm columns) drawn once from `NMF_SEED`; upstream
    draws new ones on every call, so its logits change from run to run. The factorisation runs in float32 (its
    `1e-6` terms are below half-precision resolution).
    """

    bases: torch.Tensor

    def __init__(self, c: int) -> None:
        """`c` channels."""
        super().__init__()
        self.ham_in = ConvModule(c, c, norm=False)
        self.ham_out = ConvModule(c, c)
        start = torch.rand((1, c, NMF_RANK), generator=torch.Generator().manual_seed(NMF_SEED))
        self.register_buffer("bases", F.normalize(start, dim=1), persistent=False)

    def product(self, x: torch.Tensor) -> torch.Tensor:
        """`ham_out.conv(nmf(ham_in(x)))`: the weight times the bases first (`R` outputs), the coefficients then."""
        b, c, h, w = x.shape
        y = self.ham_in(x).float().permute(0, 2, 3, 1).reshape(b, h * w, c)  # no copy of a channels-last map
        coef, bases = nmf(y, self.bases.float().expand(b, -1, -1))
        y = coef @ (self.ham_out.conv.weight.float().flatten(1) @ bases).transpose(1, 2)
        return y.to(x.dtype).view(b, h, w, c).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, C, H, W]`."""
        return F.relu(self.ham_out.gn(self.product(x)) + x)


class LightHamHead(nn.Module):
    """The decode head on stages 2-4: logits at stride 8."""

    def __init__(self, in_channels: tuple[int, ...], channels: int, classes: int) -> None:
        """Stage channels `in_channels`, head width `channels`."""
        super().__init__()
        self.squeeze = ConvModule(sum(in_channels), channels)
        self.hamburger = Hamburger(channels)
        self.align = ConvModule(channels, channels)
        self.conv_seg = nn.Conv2d(channels, classes, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        """Stage outputs 2-4 -> logits `[B, classes, H / 8, W / 8]`."""
        size = feats[0].shape[2:]
        x = torch.cat([feats[0]] + [F.interpolate(f, size, mode="bilinear", align_corners=False) for f in feats[1:]], 1)
        return self.conv_seg(self.align(self.hamburger(self.squeeze(x))))


class EncoderDecoder(nn.Module):
    """Mmseg `extract_feat` + `decode_head.forward`."""

    def __init__(self, backbone: MSCAN, decode_head: LightHamHead) -> None:
        """Backbone and head."""
        super().__init__()
        self.backbone, self.decode_head = backbone, decode_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised image `[B, 3, H, W]` (sides divisible by 32) -> logits `[B, classes, H / 8, W / 8]`."""
        return self.decode_head(self.backbone(x)[1:])


def build(arch: str, classes: int = 150) -> EncoderDecoder:
    """The network of `arch` (a key of `ARCHS`), randomly initialised."""
    dims, ratios, depths, channels = ARCHS[arch]
    return EncoderDecoder(MSCAN(dims, ratios, depths), LightHamHead(dims[1:], channels, classes))
