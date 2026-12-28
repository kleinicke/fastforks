# Copyright 2020 The MMSegmentation Authors (Apache-2.0, see LICENSE in this directory); condensed from
# mmsegmentation v1.2.2 (mmseg/models/backbones/mscan.py, mmseg/models/decode_heads/ham_head.py): inference only,
# feature maps kept as `[B, C, H, W]` (upstream flattens them to tokens between the blocks).
"""MSCAN, SegNeXt's encoder, and its head's matrix factorisation, as plain PyTorch modules (SegNeXt, GeoCalib).

`MSCAN`: four stages of multi-scale convolutional attention blocks (a 5 x 5 depthwise conv, then depthwise strip convs
of 7, 11 and 21 taps, summed and used as attention weights) with conv MLPs; state-dict compatible with mmsegmentation.
`fold` folds its BatchNorms and layer scales into the convs, `kernels.prepare` puts it on CUDA kernels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.bn_fold import bn_scale_shift

NMF_STEPS = 7  # fixed: the configs' `eval_steps`
NMF_EPS = 1e-6  # fixed: upstream constant
_PARTS = 16  # of the long sums on AMD GPUs


class Mlp(nn.Module):
    """1 x 1 conv, 3 x 3 depthwise conv, GELU, 1 x 1 conv."""

    def __init__(self, c: int, hidden: int) -> None:
        """`c` channels, `hidden` inside."""
        super().__init__()
        self.fc1 = nn.Conv2d(c, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)
        self.fc2 = nn.Conv2d(hidden, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, C, H, W]`."""
        return self.fc2(F.gelu(self.dwconv(self.fc1(x))))


class MSCAAttention(nn.Module):
    """Multi-scale strip-conv attention: `conv3(sum of the depthwise branches) * x`."""

    # Explicit types for the strip-convolution branches registered with setattr below.
    conv0_1: nn.Conv2d
    conv0_2: nn.Conv2d
    conv1_1: nn.Conv2d
    conv1_2: nn.Conv2d
    conv2_1: nn.Conv2d
    conv2_2: nn.Conv2d

    def __init__(self, c: int) -> None:
        """`c` channels."""
        super().__init__()
        self.conv0 = nn.Conv2d(c, c, 5, padding=2, groups=c)
        for i, k in enumerate((7, 11, 21)):
            setattr(self, f"conv{i}_1", nn.Conv2d(c, c, (1, k), padding=(0, k // 2), groups=c))
            setattr(self, f"conv{i}_2", nn.Conv2d(c, c, (k, 1), padding=(k // 2, 0), groups=c))
        self.conv3 = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, C, H, W]`."""
        a = self.conv0(x).contiguous()  # NCHW: PyTorch's native depthwise kernel runs the strip convs; cuDNN's
        a0 = self.conv0_2(self.conv0_1(a))  # channels-last grouped conv is 2.5x slower (sm_120, CUDA 13)
        a1 = self.conv1_2(self.conv1_1(a))
        a2 = self.conv2_2(self.conv2_1(a))
        a = a + a0 + a1 + a2
        if not x.is_contiguous():
            a = a.contiguous(memory_format=torch.channels_last)
        return self.conv3(a) * x


class MSCASpatialAttention(nn.Module):
    """1 x 1 conv, GELU, `MSCAAttention`, 1 x 1 conv, plus the input (times `res_scale` once folded, see `fold`)."""

    res_scale: torch.Tensor | None

    def __init__(self, c: int) -> None:
        """`c` channels."""
        super().__init__()
        self.proj_1 = nn.Conv2d(c, c, 1)
        self.spatial_gating_unit = MSCAAttention(c)
        self.proj_2 = nn.Conv2d(c, c, 1)
        self.register_buffer("res_scale", None, persistent=False)  # set by `fold`

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, C, H, W]`."""
        y = self.proj_2(self.spatial_gating_unit(F.gelu(self.proj_1(x))))
        return y + x if self.res_scale is None else torch.addcmul(y, x, self.res_scale)


class MSCABlock(nn.Module):
    """BatchNorm + attention and BatchNorm + MLP, each a residual branch with a per-channel scale."""

    def __init__(self, c: int, mlp_ratio: int) -> None:
        """`c` channels, MLP width `c * mlp_ratio`."""
        super().__init__()
        self.norm1: nn.Module = nn.BatchNorm2d(c)
        self.attn = MSCASpatialAttention(c)
        self.norm2: nn.Module = nn.BatchNorm2d(c)
        self.mlp = Mlp(c, c * mlp_ratio)
        self.layer_scale_1: nn.Parameter | None = nn.Parameter(torch.ones(c))
        self.layer_scale_2: nn.Parameter | None = nn.Parameter(torch.ones(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, C, H, W]`."""
        a = self.attn(self.norm1(x))
        if self.layer_scale_1 is None or self.layer_scale_2 is None:  # folded: `a` is the sum
            return a + self.mlp(self.norm2(a))
        x = torch.addcmul(x, a, self.layer_scale_1[:, None, None])
        return torch.addcmul(x, self.mlp(self.norm2(x)), self.layer_scale_2[:, None, None])


class StemConv(nn.Module):
    """Two stride-2 3 x 3 convs (BatchNorm after each, GELU between): stride 4."""

    def __init__(self, c: int) -> None:
        """3 -> `c` channels."""
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(3, c // 2, 3, 2, 1),
            nn.BatchNorm2d(c // 2),
            nn.GELU(),
            nn.Conv2d(c // 2, c, 3, 2, 1),
            nn.BatchNorm2d(c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` -> `[B, C, H / 4, W / 4]`."""
        return self.proj(x)


class OverlapPatchEmbed(nn.Module):
    """Stride-2 3 x 3 conv + BatchNorm."""

    def __init__(self, c_in: int, c: int) -> None:
        """`c_in` -> `c` channels."""
        super().__init__()
        self.proj = nn.Conv2d(c_in, c, 3, 2, 1)
        self.norm: nn.Module = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C_in, H, W]` -> `[B, C, H / 2, W / 2]`."""
        return self.norm(self.proj(x))


class MSCAN(nn.Module):
    """The backbone: feature maps at strides 4, 8, 16 and 32."""

    def __init__(self, dims: tuple[int, ...], mlp_ratios: tuple[int, ...], depths: tuple[int, ...]) -> None:
        """Per stage: channels, MLP ratio, number of blocks."""
        super().__init__()
        self.stages = len(dims)
        for i, (c, r, d) in enumerate(zip(dims, mlp_ratios, depths, strict=True)):
            setattr(self, f"patch_embed{i + 1}", StemConv(c) if i == 0 else OverlapPatchEmbed(dims[i - 1], c))
            setattr(self, f"block{i + 1}", nn.ModuleList(MSCABlock(c, r) for _ in range(d)))
            setattr(self, f"norm{i + 1}", nn.LayerNorm(c))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Normalised image -> the four stage outputs (LayerNorm over the channels after each stage)."""
        outs = []
        for i in range(1, self.stages + 1):
            x = getattr(self, f"patch_embed{i}")(x)
            for blk in getattr(self, f"block{i}"):
                x = blk(x)
            x = getattr(self, f"norm{i}")(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            outs.append(x)
        return outs


def _tall(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`a.mT @ b` of `[B, N, D]` and `[B, N, R]`, N much larger than D and R.

    AMD's rocBLAS is slow on such a sum: D 256, N 8192, R 16 in fp32 226 us on an RX 7900 XTX, in 16 parts 37.
    """
    n = a.shape[1]
    if not torch.version.hip or n % _PARTS or n < 64 * _PARTS:
        return a.mT @ b
    a, b = (t.reshape(t.shape[0], _PARTS, n // _PARTS, t.shape[2]) for t in (a, b))
    return (a.mT @ b).sum(1)


def nmf(x: torch.Tensor, bases: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-`R` non-negative factors `[B, N, R]`, `[B, D, R]` of `x` `[B, N, D]` (>= 0) from start `bases` `[B, D, R]`.

    `x` is near `coef @ bases.mT`.

    Upstream `NMF2D` (`inv_t = 1`): softmax start coefficients, `NMF_STEPS` multiplicative updates of coefficients and
    bases, one more of the coefficients.
    """
    coef = torch.softmax(x @ bases, -1)
    for _ in range(NMF_STEPS):
        coef = coef * (x @ bases) / (coef @ (bases.transpose(1, 2) @ bases) + NMF_EPS)
        bases = bases * _tall(x, coef) / (bases @ _tall(coef, coef) + NMF_EPS)
    return coef * (x @ bases) / (coef @ (bases.transpose(1, 2) @ bases) + NMF_EPS), bases


def _bn_affine(bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """The eval BatchNorm as `scale, shift` (float64)."""
    assert bn.running_var is not None  # noqa: S101 - inference BatchNorm
    assert bn.running_mean is not None  # noqa: S101
    return bn_scale_shift(bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps, dtype=torch.float64, div=True)


def _fold_after(conv: nn.Module, bn: nn.Module) -> None:
    """`bn(conv(x))` -> `conv(x)` (any conv, bias required)."""
    assert isinstance(conv, nn.Conv2d)  # noqa: S101 - the stem / patch-embedding pairs
    assert isinstance(bn, nn.BatchNorm2d)  # noqa: S101
    scale, shift = _bn_affine(bn)
    assert conv.bias is not None  # noqa: S101 - the checkpoints' convs
    conv.weight.data = (conv.weight.double() * scale[:, None, None, None]).to(conv.weight.dtype)
    conv.bias.data = (conv.bias.double() * scale + shift).to(conv.bias.dtype)


def _fold_before(bn: nn.Module, conv: nn.Conv2d) -> None:
    """`conv(bn(x))` -> `conv(x)` (1 x 1 conv, no padding)."""
    assert isinstance(bn, nn.BatchNorm2d)  # noqa: S101 - the blocks' `norm1` / `norm2`
    scale, shift = _bn_affine(bn)
    assert conv.bias is not None  # noqa: S101 - the blocks' `proj_1` / `fc1`
    assert conv.kernel_size == (1, 1)  # noqa: S101
    w = conv.weight.double()
    conv.bias.data = (conv.bias.double() + w[:, :, 0, 0] @ shift).to(conv.bias.dtype)
    conv.weight.data = (w * scale[None, :, None, None]).to(conv.weight.dtype)


def _fold_scale(conv: nn.Conv2d, gamma: torch.Tensor, shift: torch.Tensor | None = None) -> None:
    """`gamma[:, None, None] * (conv(x) + shift)` -> `conv(x)`."""
    assert conv.bias is not None  # noqa: S101 - the blocks' `proj_2` / `fc2`
    gamma = gamma.double()
    conv.weight.data = (conv.weight.double() * gamma[:, None, None, None]).to(conv.weight.dtype)
    bias = conv.bias.double() if shift is None else conv.bias.double() + shift
    conv.bias.data = (bias * gamma).to(conv.bias.dtype)


def _fold_block(m: MSCABlock) -> None:
    """One block: `x + ls1 * (p2(..(p1(n1(x)))) + n1(x))` -> `addcmul(p2'(..(p1'(x))), x, 1 + ls1 * scale1)`."""
    assert m.layer_scale_1 is not None  # noqa: S101 - not folded yet
    assert m.layer_scale_2 is not None  # noqa: S101
    assert isinstance(m.norm1, nn.BatchNorm2d)  # noqa: S101
    scale, shift = _bn_affine(m.norm1)
    _fold_before(m.norm1, m.attn.proj_1)
    _fold_scale(m.attn.proj_2, m.layer_scale_1, shift)
    # The folded inference buffer must not retain a graph to the discarded parameters.
    m.attn.res_scale = (1 + m.layer_scale_1.double() * scale).to(m.attn.proj_2.weight.dtype)[:, None, None].detach()
    _fold_before(m.norm2, m.mlp.fc1)
    _fold_scale(m.mlp.fc2, m.layer_scale_2)
    m.norm1 = m.norm2 = nn.Identity()
    m.layer_scale_1 = m.layer_scale_2 = None


def fold(model: nn.Module) -> None:
    """Fold every BatchNorm and layer scale of the MSCANs in `model` into a neighbouring conv, in float64.

    Stem / patch embeddings: the BatchNorm into the conv before it. Blocks: `norm1` / `norm2` into `proj_1` / `fc1`,
    `layer_scale_1` / `layer_scale_2` into `proj_2` / `fc2`; the attention's inner residual (`+ norm1(x)`) and the
    block's become one `addcmul` with the per-channel `res_scale`. Saves two BatchNorms, two broadcast multiplies and
    two adds per block; call after loading the state dict.
    """
    for m in model.modules():
        if isinstance(m, StemConv):
            for i in (0, 3):
                _fold_after(m.proj[i], m.proj[i + 1])
                m.proj[i + 1] = nn.Identity()
        elif isinstance(m, OverlapPatchEmbed):
            _fold_after(m.proj, m.norm)
            m.norm = nn.Identity()
        elif isinstance(m, MSCABlock) and m.layer_scale_1 is not None:
            _fold_block(m)
