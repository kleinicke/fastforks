"""SEA-RAFT network (Wang, Lipson & Deng, ECCV 2024) as princeton-vl/SEA-RAFT builds it (`core/raft.py`).

Inference only.

Ported from princeton-vl/SEA-RAFT (BSD-3-Clause, see `LICENSE`) with the same module tree, so the released
checkpoints load as they are. Changes: no torchvision / huggingface_hub import (the ImageNet initialisation and the
hub mixin are training-time only); the input is already scaled to [-1, 1] and padded (the core does both, as the
card's `[io]` says); the flow is upsampled (and the upsampling weights predicted) after the last iteration only,
which is upstream's `final`; the uncertainty (`info`) channels of the flow head are not returned; with `fp16=True`
the encoders and the update block run under fp16 autocast while the correlation and its lookup stay float32.

- Context encoder (ResNet18 / ResNet34 stages, batch norm) on both images stacked as 6 channels, then a 3 x 3 conv:
  the initial hidden state and the context features (no activation). The flow head on the hidden state gives the
  initial flow (direct regression, iteration 0).
- Feature encoder (same architecture, 3 channels) on each image: stride 8. All-pairs correlation (dot product /
  sqrt(C)) against fmap2 bilinearly downsampled by 2 per level (4 levels); each iteration samples a (2r + 1)^2 window
  around the current match on every level (bilinear, `grid_sample`).
- Update block: motion encoder (correlation + flow convs), two ConvNeXt blocks on [hidden | context | motion]; the
  flow head adds a delta flow at 1/8 resolution.
- Upsampling: convex combination of 3 x 3 neighbours with predicted weights.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
from torch import nn

from fastforks._core.mlx_cast import to_float32
from fastforks.flow._raft import (
    BasicUpdateBlock,
    ResNetFPN,
    conv3x3,
    convex_upsample,
    coords_grid,
    pyramid_lookup,
)

FACTOR = 8  # fixed: the encoders downsample by 8 (three stride-2 stages)


@dataclass(frozen=True)
class Config:
    """Architecture of one SEA-RAFT size (the fields of upstream's `config/eval/*.json` that shape the network)."""

    blocks: tuple[int, int, int]  # BasicBlocks per stage: resnet18 (2, 2, 2), resnet34 (3, 4, 6)
    block_dims: tuple[int, int, int]
    initial_dim: int
    dim: int  # hidden state and context channels
    radius: int  # correlation lookup radius
    levels: int  # correlation pyramid levels
    num_blocks: int  # ConvNeXt blocks in the update block


SMALL = Config(
    blocks=(2, 2, 2), block_dims=(64, 128, 256), initial_dim=64, dim=128, radius=4, levels=4, num_blocks=2
)  # fixed: upstream config/eval/*-S.json (pretrain resnet18)
MEDIUM = Config(
    blocks=(3, 4, 6), block_dims=(64, 128, 256), initial_dim=64, dim=128, radius=4, levels=4, num_blocks=2
)  # fixed: upstream config/eval/*-M.json and *-L.json (pretrain resnet34; L = M weights with 12 iterations)


class SEARAFT(nn.Module):
    """SEA-RAFT: `(image1, image2)` in `[-1, 1]`, H and W multiples of 8 -> flow `[B, 2, H, W]` (image1 to image2)."""

    def __init__(self, cfg: Config) -> None:
        """Build the network for one size (`SMALL`, `MEDIUM`)."""
        super().__init__()
        self.cfg = cfg
        dim = cfg.dim
        self.cnet = ResNetFPN(cfg, 6, 2 * dim)
        self.init_conv = conv3x3(2 * dim, 2 * dim)
        self.upsample_weight = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(dim * 2, 64 * 9, 1, padding=0)
        )
        self.flow_head = nn.Sequential(
            nn.Conv2d(dim, 2 * dim, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(2 * dim, 6, 3, padding=1)
        )
        self.fnet = ResNetFPN(cfg, 3, 2 * dim)
        self.update_block = BasicUpdateBlock(dim, cfg.num_blocks, cfg.levels * (2 * cfg.radius + 1) ** 2)
        self.fp16 = False  # fp16 autocast for the encoders and the update block (CUDA)
        self.corr = "volume"  # `pyramid_lookup`'s corr: "volume", "window" or "auto"

    def _amp(self, device: torch.device) -> contextlib.AbstractContextManager:
        return torch.autocast(device.type, torch.float16) if self.fp16 else contextlib.nullcontext()

    def forward(self, image1: torch.Tensor, image2: torch.Tensor, iters: int) -> torch.Tensor:
        """Flow after `iters` updates, float32 `[B, 2, H, W]`."""
        cfg = self.cfg
        b, _, h, w = image1.shape
        with self._amp(image1.device):
            net, context = self.init_conv(self.cnet(torch.cat([image1, image2], dim=1))).split(cfg.dim, dim=1)
            flow = to_float32(self.flow_head(net)[:, :2])
            fmaps = self.fnet(torch.cat([image1, image2], dim=0))  # batch norm in eval mode: per-image as upstream
        # `.float()` keeps the correlation in float16 on MLX: float32 there costs ~4 GB and ~25% of the time at 1080p
        # for a golden gain of 0.00169 -> 0.00164 (spring, tol 0.002)
        fmap1, fmap2 = fmaps.float().chunk(2, dim=0)
        lookup = pyramid_lookup(fmap1, fmap2, cfg.levels, cfg.radius, self.corr)
        del fmaps, fmap1, fmap2
        grid = coords_grid(b, h // FACTOR, w // FACTOR, image1.device)
        for _ in range(iters):
            corr = lookup(grid + flow)
            with self._amp(image1.device):
                net = self.update_block(net, context, corr, flow)
                delta = self.flow_head(net)[:, :2]
            flow = flow + to_float32(delta)
            del corr
        del lookup
        with self._amp(image1.device):
            mask = 0.25 * self.upsample_weight(net)
        return convex_upsample(flow, to_float32(mask), FACTOR)
