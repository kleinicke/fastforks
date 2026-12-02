"""ZipDepth (Tosi et al.), inference only: the network of `zipdepth/model/architecture.py` (MIT, (c) 2026 Fabio Tosi).

Differences to upstream: no training code or weight init, no `small` / `large` / `giant` table (the config comes from
the card), no efficient-global-attention block (only used by `global_mode="full"`, the released weights are
`"balanced"`), no half-resolution-off decoder; `fuse` is a function folding every RepVGG block and every
conv + batch-norm pair into one convolution (upstream does the same in `fuse_for_inference`).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_weights


class ConvBN(nn.Module):
    """Conv + BatchNorm + ReLU (the batch norm is folded by `fuse`)."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1) -> None:
        """Build the block."""
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return self.act(self.bn(self.conv(x)))


class QARepBlock(nn.Module):
    """RepVGG block: 3x3 + 1x1 (+ identity) branches, each with a batch norm, then ReLU (`fuse` makes one 3x3)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        """Build the block."""
        super().__init__()
        self.has_identity = c_in == c_out and stride == 1
        self.branch_3x3 = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out))
        self.branch_1x1 = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, 0, bias=False), nn.BatchNorm2d(c_out))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        out = self.branch_3x3(x) + self.branch_1x1(x)
        return self.act(out + x if self.has_identity else out)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation."""

    def __init__(self, dim: int, reduction: int = 8) -> None:
        """Build the block."""
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False), nn.ReLU(), nn.Conv2d(hidden, dim, 1, bias=False), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return x * self.fc(self.pool(x))


class StripPoolingAttention(nn.Module):
    """Gate from the row and column means."""

    def __init__(self, dim: int) -> None:
        """Build the block."""
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, groups=dim, bias=False), nn.BatchNorm2d(dim), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return x * self.gate_conv(x.mean(dim=3, keepdim=True) + x.mean(dim=2, keepdim=True))


class GlobalContextBlock(nn.Module):
    """GCNet-style global context (batch norm instead of layer norm)."""

    def __init__(self, dim: int, reduction: int = 4) -> None:
        """Build the block."""
        super().__init__()
        self.context_weight = nn.Conv2d(dim, 1, 1)
        hidden = max(dim // reduction, 8)
        self.transform = nn.Sequential(
            nn.Conv2d(dim, hidden, 1), nn.BatchNorm2d(hidden), nn.ReLU(), nn.Conv2d(hidden, dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        b, c, h, w = x.shape
        mask = F.softmax(self.context_weight(x).reshape(b, 1, h * w), dim=-1)
        context = torch.bmm(x.reshape(b, c, h * w), mask.transpose(1, 2)).unsqueeze(-1)
        return x + self.transform(context)


class MinimalMultiScale(nn.Module):
    """Two depthwise 3x3 convolutions (dilation 1 and 2) with a residual."""

    def __init__(self, dim: int) -> None:
        """Build the block."""
        super().__init__()
        self.branch1 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.branch2 = nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return x + self.bn(self.branch1(x) + self.branch2(x))


def _groups(c_in: int, c_out: int) -> int:
    return next(g for g in (4, 2, 1) if c_in % g == 0 and c_out % g == 0)


class MinimalCrossScale(nn.Module):
    """Exchange between the two coarsest scales (nearest up, average-pool down, weight 0.3)."""

    def __init__(self, dim_high: int, dim_low: int) -> None:
        """Build the block."""
        super().__init__()
        self.low_to_high = nn.Conv2d(dim_low, dim_high, 1, groups=_groups(dim_low, dim_high), bias=False)
        self.high_to_low = nn.Conv2d(dim_high, dim_low, 1, groups=_groups(dim_high, dim_low), bias=False)

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the block."""
        up = F.interpolate(self.low_to_high(x_low), size=x_high.shape[2:], mode="nearest")
        h, w = x_low.shape[-2:]
        down = F.adaptive_avg_pool2d(self.high_to_low(x_high), (h, w))
        return x_high + up * 0.3, x_low + down * 0.3


class LightweightSPPF(nn.Module):
    """SPPF with a quarter of the channels as hidden width."""

    def __init__(self, c1: int, c2: int, k: int = 5) -> None:
        """Build the block."""
        super().__init__()
        hidden = c1 // 4
        self.cv1 = ConvBN(c1, hidden, 1)
        self.cv2 = ConvBN(hidden * 4, c2, 1)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class UltraLightFusion(nn.Module):
    """Decoder fusion: two grouped 1x1 projections, the coarse one bilinearly upsampled, sum, batch norm, ReLU."""

    def __init__(self, high_ch: int, low_ch: int, out_ch: int) -> None:
        """Build the block."""
        super().__init__()
        self.proj_high = nn.Conv2d(high_ch, out_ch, 1, groups=_groups(high_ch, out_ch), bias=False)
        self.proj_low = nn.Conv2d(low_ch, out_ch, 1, groups=_groups(low_ch, out_ch), bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        x_low = F.interpolate(x_low, size=x_high.shape[2:], mode="bilinear", align_corners=False)
        return self.act(self.bn(self.proj_high(x_high) + self.proj_low(x_low)))


class FastConvexUpsample(nn.Module):
    """x2 upsampling of the depth.

    A convex combination of the 3x3 neighbours (`unfold`), or a learned blend of nearest and bilinear (`where_conv`,
    the variant without `unfold`).
    """

    def __init__(self, feat_ch: int, scale: int = 2, *, unfold: bool = True) -> None:
        """Build the block."""
        super().__init__()
        self.scale, self.unfold = scale, unfold
        if unfold:
            hidden = max(feat_ch // 4, 8)
            self.mask_pred = nn.Sequential(
                nn.Conv2d(feat_ch, hidden, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(),
                nn.Conv2d(hidden, 9 * scale * scale, 1),
            )
        else:
            hidden = max(feat_ch // 2, 8)
            self.where_conv = nn.Sequential(
                nn.Conv2d(feat_ch, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(),
                nn.Conv2d(hidden, hidden, 5, padding=2, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(),
                nn.Conv2d(hidden, 1, 1, bias=False),
            )

    def forward(self, feat: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """Upsample `depth` `[B, 1, h, w]` to `[B, 1, s h, s w]` (ReLU)."""
        s = self.scale
        if not self.unfold:
            nearest = F.interpolate(depth, scale_factor=s, mode="nearest")
            bilinear = F.interpolate(depth, scale_factor=s, mode="bilinear", align_corners=False)
            alpha = torch.sigmoid(
                F.interpolate(self.where_conv(feat), scale_factor=s, mode="bilinear", align_corners=False)
            )
            return F.relu(alpha * nearest + (1.0 - alpha) * bilinear)
        b, _, h, w = depth.shape
        mask = F.softmax(self.mask_pred(feat).view(b, 9, s * s, h, w), dim=1)
        neighbours = F.unfold(F.pad(depth, (1, 1, 1, 1), mode="replicate"), 3).view(b, 9, 1, h, w)
        return F.relu(F.pixel_shuffle((mask * neighbours).sum(1).view(b, s * s, h, w), s))


class Decoder(nn.Module):
    """FPN decoder to 1/2 resolution, a depth head there and the x2 upsampling."""

    def __init__(self, enc_dims: list[int], half_ch: int, dec_ch: int, half_dec_ch: int, *, unfold: bool) -> None:
        """Build the decoder."""
        super().__init__()
        c1, c2, c3, c4 = enc_dims
        ch4, ch3, ch2, ch1 = dec_ch * 3, dec_ch * 2, int(dec_ch * 1.5), dec_ch
        self.proj4 = ConvBN(c4, ch4, 1)
        self.fuse3 = UltraLightFusion(c3, ch4, ch3)
        self.fuse2 = UltraLightFusion(c2, ch3, ch2)
        self.fuse1 = UltraLightFusion(c1, ch2, ch1)
        self.fuse_half = UltraLightFusion(half_ch, ch1, half_dec_ch)
        self.head_half = nn.Conv2d(half_dec_ch, 1, 3, padding=1)
        self.convex_up = FastConvexUpsample(half_dec_ch, 2, unfold=unfold)

    def forward(self, s_half: torch.Tensor, feats: list[torch.Tensor]) -> torch.Tensor:
        """Depth `[B, 1, H, W]` from the encoder's half-resolution stem output and four scales."""
        c1, c2, c3, c4 = feats
        f1 = self.fuse1(c1, self.fuse2(c2, self.fuse3(c3, self.proj4(c4))))
        f_half = self.fuse_half(s_half, f1)
        return self.convex_up(f_half, self.head_half(f_half))


class Encoder(nn.Module):
    """RepVGG stages with strip pooling (stage 2), squeeze-excitation and global context (stage 3), SPPF."""

    def __init__(self, dims: list[int], depths: list[int]) -> None:
        """Build the encoder."""
        super().__init__()
        self.stem_half = ConvBN(3, dims[0] // 2, 3, 2)
        self.stem_quarter = ConvBN(dims[0] // 2, dims[0], 3, 2)
        self.stage1 = nn.Sequential(*[QARepBlock(dims[0], dims[0]) for _ in range(depths[0])])
        self.down2 = QARepBlock(dims[0], dims[1], 2)
        self.stage2 = nn.Sequential(
            *[QARepBlock(dims[1], dims[1]) for _ in range(depths[1])],
            MinimalMultiScale(dims[1]),
            StripPoolingAttention(dims[1]),
        )
        self.down3 = QARepBlock(dims[1], dims[2], 2)
        self.stage3 = nn.Sequential(
            *[QARepBlock(dims[2], dims[2]) for _ in range(depths[2])],
            ChannelAttention(dims[2]),
            GlobalContextBlock(dims[2]),
        )
        self.down4 = QARepBlock(dims[2], dims[3], 2)
        self.stage4 = nn.Sequential(*[QARepBlock(dims[3], dims[3]) for _ in range(depths[3])])
        self.spp = LightweightSPPF(dims[3], dims[3])
        self.cross_scale = MinimalCrossScale(dims[2], dims[3])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Half-resolution stem output and the four scales."""
        s_half = self.stem_half(x)
        s1 = self.stage1(self.stem_quarter(s_half))
        s2 = self.stage2(self.down2(s1))
        s3 = self.stage3(self.down3(s2))
        s4 = self.spp(self.stage4(self.down4(s3)))
        s3, s4 = self.cross_scale(s3, s4)
        return s_half, [s1, s2, s3, s4]


class ZipDepth(nn.Module):
    """`[B, 3, H, W]` normalised image (H, W multiples of 32) -> `[B, 1, H, W]` relative inverse depth."""

    def __init__(self, dims: list[int], depths: list[int], dec_ch: int, half_dec_ch: int, *, unfold: bool) -> None:
        """Build the network; `mean` / `std` are in the checkpoint (the runner normalises, the network does not)."""
        super().__init__()
        self.encoder = Encoder(dims, depths)
        self.decoder = Decoder(dims, dims[0] // 2, dec_ch, half_dec_ch, unfold=unfold)
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Depth of a normalised image."""
        return self.decoder(*self.encoder(x))


def _fuse_pair(conv: Any, bn: Any) -> Any:  # noqa: ANN401 - modules found by name in the tree
    """One biased convolution equal to `bn(conv(x))` (eval mode)."""
    w, b = fuse_conv_bn_weights(conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias)
    out = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        bias=True,
    )
    out.weight, out.bias = nn.Parameter(w.detach()), nn.Parameter(b.detach())
    return out


class _Fused(nn.Module):
    """A fused convolution and the activation after it."""

    def __init__(self, conv: nn.Conv2d, act: nn.Module) -> None:
        """Wrap the pair."""
        super().__init__()
        self.conv, self.act = conv, act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the pair."""
        return self.act(self.conv(x))


def _rep_kernel(m: QARepBlock) -> nn.Conv2d:
    """The block's three branches as one 3x3 convolution."""
    c3, b3 = m.branch_3x3
    c1, b1 = m.branch_1x1
    k3 = _fuse_pair(c3, b3)
    k1 = _fuse_pair(c1, b1)
    weight = k3.weight + F.pad(k1.weight, [1, 1, 1, 1])
    bias = k3.bias + k1.bias
    if m.has_identity:
        idx = torch.arange(weight.shape[0])
        weight[idx, idx, 1, 1] += 1.0
    out = nn.Conv2d(c3.in_channels, c3.out_channels, 3, c3.stride, 1, bias=True)  # ty: ignore[invalid-argument-type]
    out.weight, out.bias = nn.Parameter(weight.detach()), nn.Parameter(bias.detach())
    return out


@torch.no_grad()
def fuse(net: nn.Module) -> nn.Module:
    """Fold every RepVGG block and every conv + batch-norm pair (also in `Sequential`s) into one convolution."""
    for name, m in list(net.named_children()):
        if isinstance(m, QARepBlock):
            setattr(net, name, _Fused(_rep_kernel(m), m.act))
        elif isinstance(m, ConvBN):
            setattr(net, name, _Fused(_fuse_pair(m.conv, m.bn), m.act))
        else:
            fuse(m)
            if isinstance(m, nn.Sequential):
                for i in range(len(m) - 1):
                    if isinstance(m[i], nn.Conv2d) and isinstance(m[i + 1], nn.BatchNorm2d):
                        m[i], m[i + 1] = _fuse_pair(m[i], m[i + 1]), nn.Identity()
    return net
