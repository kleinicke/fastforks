"""RAFT-style pieces several flow families share (portable PyTorch).

`convex_upsample`: RAFT's learned 3x3 convex upsampling (RAFT, SEA-RAFT, FlowSeek, ReCoVER). `corr_pyramid` /
`corr_lookup`: SEA-RAFT's correlation pyramid (fmap2 halved bilinearly per level, not the pooled volume of RAFT) and
its window lookup (SEA-RAFT, FlowSeek). The kernels modes replace them with `flow_upsample.convex` and the fused
correlation lookups.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from fastforks._core.sampling import grid_sample


def convex_upsample(flow: torch.Tensor, mask: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """Flow `[B, C, h, w]` at 1/`factor` -> `factor` times it at full size: convex 3x3 combination by `mask` logits.

    `mask`: `[B, 9 * factor^2, h, w]`, a softmax over the 9 neighbours per output sub-pixel.
    """
    b, c, h, w = flow.shape
    m = torch.softmax(mask.view(b, 1, 9, factor, factor, h, w), dim=2)
    up = F.unfold(factor * flow, kernel_size=3, padding=1).view(b, c, 9, 1, 1, h, w)
    up = torch.sum(m * up, dim=2)
    return up.permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * factor, w * factor)


def corr_pyramid(fmap1: torch.Tensor, fmap2: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Correlation of fmap1 with fmap2 halved `l` times (bilinear), `[B * h * w, 1, h2, w2]` per level."""
    b, c, h, w = fmap1.shape
    f1 = fmap1.reshape(b, c, h * w).transpose(1, 2)
    out = []
    for level in range(levels):
        h2, w2 = fmap2.shape[-2:]
        corr = torch.matmul(f1, fmap2.reshape(b, c, h2 * w2)).div_(math.sqrt(c))  # in place: the peak memory
        out.append(corr.reshape(b * h * w, 1, h2, w2))
        if level + 1 < levels:  # no halving after the last level
            fmap2 = F.interpolate(fmap2, scale_factor=0.5, mode="bilinear", align_corners=False)
    return out


def corr_lookup(pyramid: list[torch.Tensor], coords: torch.Tensor, radius: int) -> torch.Tensor:
    """Correlation windows around `coords` `[B, 2, h, w]` on every level -> `[B, levels * (2r + 1)^2, h, w]`."""
    side = 2 * radius + 1
    d = torch.linspace(-radius, radius, side, device=coords.device)
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    delta = torch.stack([dy, dx], dim=-1).view(1, side, side, 2)  # as upstream: (dy, dx) offsets (x, y)
    b, _, h, w = coords.shape
    centroids = coords.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 2)
    out = []
    for i, corr in enumerate(pyramid):
        ch, cw = corr.shape[-2:]
        gx, gy = (centroids / 2**i + delta).split([1, 1], dim=-1)
        grid = torch.cat([2 * gx / (cw - 1) - 1, 2 * gy / (ch - 1) - 1], dim=-1)
        out.append(grid_sample(corr, grid, align_corners=True).view(b, h, w, -1))
    return torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous()
