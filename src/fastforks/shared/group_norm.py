"""GroupNorm on large channels-last CUDA maps from per-channel statistics (fastforks).

PyTorch's GroupNorm on a channels-last tensor is slow on big maps (RealPLKSR at 512 x 512: 4.2 ms per block, 40 % of
the network). `group_norm` computes the same result from per-channel `var_mean` (float32 group statistics by the law
of total variance) and one multiply-add. Measured on an RTX 5060 Ti (2026-11-14, 86 shapes, fp16 and fp32): 1.1-10x
faster from 8 M elements on and from 4 M with at least 512 K elements per (sample, group); below, its ~0.2 ms floor
loses in isolation, so small maps keep `F.group_norm`.
`group_norm_stats` skips the size rule for nets where the whole network says otherwise (RealPLKSR: 1.1-1.3x faster
at 128-192 px with it). The output dtype follows GroupNorm's (float32 under autocast), the values agree within fp16
rounding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override

MIN_NUMEL = 1 << 23  # from here on the statistics path
MIN_NUMEL_LARGE_GROUPS = 1 << 22  # ... and from here on when a (sample, group) holds at least MIN_PER_GROUP elements
MIN_PER_GROUP = 1 << 19
_NCHW = 4


def group_norm(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """`norm(x)`; large 4-D channels-last inputs from per-channel statistics."""
    n = x.numel()
    if n >= MIN_NUMEL or (n >= MIN_NUMEL_LARGE_GROUPS and n // (x.shape[0] * norm.num_groups) >= MIN_PER_GROUP):
        return group_norm_stats(norm, x)
    return F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)


def _affine(norm: nn.GroupNorm, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The float32 `[B, C]` factors and offsets with which `norm(x) = x * factor + offset`."""
    b, c = x.shape[:2]
    g = norm.num_groups
    var, mean = torch.var_mean(x, dim=(2, 3), correction=0)
    var, mean = var.float().view(b, g, -1), mean.float().view(b, g, -1)
    mg = mean.mean(2, keepdim=True)
    a = torch.rsqrt((var + (mean - mg) ** 2).mean(2, keepdim=True) + norm.eps).expand(b, g, c // g)
    if norm.weight is not None:
        a = a * norm.weight.float().view(1, g, -1)
    shift = -mg * a
    if norm.bias is not None:
        shift = shift + norm.bias.float().view(1, g, -1)
    return a.reshape(b, c), shift.reshape(b, c)


def group_norm_stats(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """`norm(x)`; every 4-D channels-last input from per-channel statistics (RealPLKSR: wins below the thresholds)."""
    if x.dim() != _NCHW or x.is_contiguous() or not x.is_contiguous(memory_format=torch.channels_last):
        return F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)
    out = torch.float32 if torch.is_autocast_enabled(x.device.type) else x.dtype  # autocast runs GroupNorm in fp32
    a, shift = _affine(norm, x)
    return torch.addcmul(shift[..., None, None].to(out), x.to(out), a[..., None, None].to(out))


def group_norm_add_(norm: nn.GroupNorm, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """`norm(x) + res` into the channels-last fp16 CUDA map `x`, one pass behind the statistics."""
    from fastforks._optimize import conv_ops  # noqa: PLC0415 - CUDA kernels only

    a, shift = _affine(norm, x)
    for i in range(len(x)):
        one = x[i : i + 1]
        conv_ops.epilogue(one, res=res[i : i + 1], scale=a[i], shift=shift[i], out=one)
    return x


def group_norm_act(norm: nn.GroupNorm, x: torch.Tensor, act: int = 0, res: torch.Tensor | None = None) -> torch.Tensor:
    """`act(norm(x) + res)` of an fp16 CUDA map, channels-last, one pass behind `group_silu`'s float32 statistics.

    `act`: an activation of `_optimize.conv_ops`. Float32 weights in `norm` save their conversion.
    """
    from fastforks._optimize import conv_ops  # noqa: PLC0415 - CUDA kernels only
    from fastforks.kernels import group_silu  # noqa: PLC0415 - CUDA kernels only

    x = x.contiguous(memory_format=torch.channels_last)
    (n, c), g = x.shape[:2], norm.num_groups
    mean, rstd = group_silu.group_stats(x, g, norm.eps).view(n, g, 1, 2).unbind(-1)
    scale = rstd * norm.weight.float().view(g, -1)
    shift = norm.bias.float() - (mean * scale).view(n, c)
    out = torch.empty_like(x)
    for i, a in enumerate(scale.view(n, c)):
        one = slice(i, i + 1)
        added = None if res is None else res[one]
        conv_ops.epilogue(x[one], res=added, act=act, scale=a, shift=shift[i], out=out[one])
    return out


def fast_group_norms(net: nn.Module, *, always: bool = False) -> int:
    """Route every `nn.GroupNorm` of `net` through `group_norm` (`group_norm_stats` with `always`); the count."""
    n = 0
    for m in net.modules():
        if isinstance(m, nn.GroupNorm):
            override(m, group_norm_stats if always else group_norm)
            n += 1
    return n


def group_norm_silu(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """`F.silu(norm(x))`; fp16 channels-last CUDA maps in one `group_silu` pass (fp16 out, also under autocast)."""
    if (
        x.is_cuda
        and x.dim() == _NCHW
        and x.dtype == torch.float16
        and x.is_contiguous(memory_format=torch.channels_last)
        and norm.weight is not None
        and norm.weight.dtype == torch.float16
    ):
        from fastforks.kernels import group_silu  # noqa: PLC0415 - CUDA kernels only

        return group_silu.group_silu(norm, x, inplace=False)
    return F.silu(group_norm(norm, x))


def fuse_group_silu(net: nn.Module) -> int:
    """Each `nn.GroupNorm` followed by `nn.SiLU` in an `nn.Sequential` of `net` as one `group_norm_silu`; the count.

    The SiLU becomes `nn.Identity`. Under autocast the fused pair keeps the fp16 map: no float32 GroupNorm output
    and no casts back for the next fp16 convolution.
    """
    n = 0
    for seq in net.modules():
        if isinstance(seq, nn.Sequential):
            for i in range(len(seq) - 1):
                if isinstance(seq[i], nn.GroupNorm) and isinstance(seq[i + 1], nn.SiLU):
                    override(seq[i], group_norm_silu)
                    seq[i + 1] = nn.Identity()
                    n += 1
    return n
