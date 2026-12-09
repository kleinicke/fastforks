"""RAFT-style pieces several flow families share (portable PyTorch).

`convex_upsample`: RAFT's learned 3x3 convex upsampling (RAFT, SEA-RAFT, FlowSeek, ReCoVER). `corr_pyramid` /
`corr_lookup`: SEA-RAFT's correlation pyramid (fmap2 halved bilinearly per level, not the pooled volume of RAFT) and
its window lookup (SEA-RAFT, FlowSeek). The kernels modes replace them with `flow_upsample.convex` and the fused
correlation lookups. `coords_grid`: the pixel grid (RAFT, SEA-RAFT, FlowSeek, MemFlow, MegaFlow). SEA-RAFT's network
modules with upstream's parameter names: `ResNetFPN` and `BasicUpdateBlock` (SEA-RAFT, FlowSeek), `ConvNextBlock`
(also ReCoVER).
"""

from __future__ import annotations

import math
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn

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


class EncoderConfig(Protocol):
    """The config fields `ResNetFPN` reads."""

    @property
    def blocks(self) -> tuple[int, int, int]: ...  # BasicBlocks per stage: resnet18 (2, 2, 2), resnet34 (3, 4, 6)
    @property
    def block_dims(self) -> tuple[int, int, int]: ...
    @property
    def initial_dim(self) -> int: ...


def conv1x1(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=1, stride=stride, padding=0)


def conv3x3(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1)


class BasicBlock(nn.Module):
    """Two 3 x 3 conv-bn-relu with a residual (1 x 1 conv-bn projection when the shape changes) and a final relu."""

    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        """Build the block."""
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.conv2 = conv3x3(cout, cout)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample: nn.Module | None = None
        if stride != 1 or cin != cout:
            # upstream: downsample = Sequential(conv1x1, bn3) with bn3 shared; SEA-RAFT's safetensors keep its tensors
            # once (as `bn3.*`), FlowSeek's checkpoints also as `downsample.1.*`; so the projection conv sits alone at
            # `downsample.0` and bn3 follows it
            self.bn3 = nn.BatchNorm2d(cout)
            self.downsample = nn.Sequential(conv1x1(cin, cout, stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Residual block."""
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        if self.downsample is not None:
            x = self.bn3(self.downsample(x))
        return self.relu(x + y)


class ResNetFPN(nn.Module):
    """7 x 7 stride-2 stem (conv-bn-relu), three ResNet stages (strides 1, 2, 2), 1 x 1 output conv: stride 8."""

    def __init__(self, cfg: EncoderConfig, cin: int, cout: int) -> None:
        """Build the encoder."""
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cfg.initial_dim, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(cfg.initial_dim)
        self.relu = nn.ReLU(inplace=True)
        dims = (cfg.initial_dim, *cfg.block_dims)
        self.layer1, self.layer2, self.layer3 = (
            nn.Sequential(*(BasicBlock(dims[i] if j == 0 else dims[i + 1], dims[i + 1], s if j == 0 else 1)
                            for j in range(n)))
            for i, (n, s) in enumerate(zip(cfg.blocks, (1, 2, 2), strict=True))
        )  # fmt: skip
        self.final_conv = conv1x1(cfg.block_dims[2], cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, cin, H, W]` -> `[B, cout, H / 8, W / 8]`."""
        x = self.relu(self.bn1(self.conv1(x)))
        return self.final_conv(self.layer3(self.layer2(self.layer1(x))))


class LayerNorm(nn.Module):
    """LayerNorm over the last (channel) dimension, with upstream's parameter names."""

    def __init__(self, dim: int, eps: float) -> None:
        """Build the norm."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised `[..., C]`."""
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


class ConvNextBlock(nn.Module):
    """7 x 7 depthwise conv, LayerNorm, Linear-GELU-Linear MLP, layer scale, residual, then a 1 x 1 conv to `cout`."""

    def __init__(self, dim: int, cout: int) -> None:
        """Build the block."""
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * cout)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * cout, dim)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.final = nn.Conv2d(dim, cout, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, dim, h, w]` -> `[B, cout, h, w]`."""
        y = self.dwconv(x).permute(0, 2, 3, 1)
        y = self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return self.final(x + y.permute(0, 3, 1, 2))


class BasicMotionEncoder(nn.Module):
    """Encodes the correlation features and the current flow; the flow is appended to the output."""

    def __init__(self, corr_channels: int, dim: int) -> None:
        """Build the encoder."""
        super().__init__()
        self.convc1 = nn.Conv2d(corr_channels, dim * 2, 1, padding=0)
        self.convc2 = nn.Conv2d(dim * 2, dim + dim // 2, 3, padding=1)
        self.convf1 = nn.Conv2d(2, dim, 7, padding=3)
        self.convf2 = nn.Conv2d(dim, dim // 2, 3, padding=1)
        self.conv = nn.Conv2d(dim * 2, dim - 2, 3, padding=1)

    def forward(self, flow: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        """Motion features `[B, dim, h, w]`."""
        cor = F.relu(self.convc2(F.relu(self.convc1(corr))))
        flo = F.relu(self.convf2(F.relu(self.convf1(flow))))
        return torch.cat([F.relu(self.conv(torch.cat([cor, flo], dim=1))), flow], dim=1)


class BasicUpdateBlock(nn.Module):
    """Motion encoder, then ConvNeXt blocks on [hidden | context | motion] -> new hidden state; all `dim` wide."""

    def __init__(self, dim: int, num_blocks: int, corr_channels: int) -> None:
        """Build the block."""
        super().__init__()
        self.encoder = BasicMotionEncoder(corr_channels, dim)
        self.refine = nn.ModuleList(ConvNextBlock(3 * dim, dim) for _ in range(num_blocks))

    def forward(self, net: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Updated hidden state."""
        inp = torch.cat([inp, self.encoder(flow, corr)], dim=1)
        for blk in self.refine:
            net = blk(torch.cat([net, inp], dim=1))
        return net


def coords_grid(b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Pixel coordinates `[B, 2, h, w]` (x, y), float32."""
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xs, ys])[None].expand(b, -1, -1, -1)
