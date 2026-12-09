"""The one BatchNorm-folding arithmetic (fastforks): eval BatchNorm -> per-channel (scale, shift) -> folded conv.

Every platform (torch, MLX, numpy) must fold bit-identically within a family, so folded weights can be stored and
shared. This module is the reference; which BatchNorm goes into which conv stays per family (discovery), only the
arithmetic is shared. The families do NOT share one arithmetic (results/fold_core/survey.md: float32 or float64
intermediates, `g * rsqrt` or `g / sqrt`, two bias orders); shipped numbers must not change, so each family passes its
own `dtype`, `div`, `order` and this module reproduces it bit for bit.

Reference, every step IEEE round to nearest even in the intermediate dtype `D` (float32 or float64), in exactly this
order, no FMA (eps is a python float, rounded to D first). `rsqrt` is the platform's: on CPU 1 / sqrt(x) (two
roundings, what numpy / MLX `1 / sqrt` give); CUDA `rsqrtf` is approximate and can differ by an ulp, so fold on the CPU
(or with `div=True`, whose sqrt and division are correctly rounded on every platform) when files are to be shared:

    v     = var + eps
    inv   = rsqrt(v)
    s     = gamma / sqrt(v)  if div else  gamma * inv              # gamma = 1 without affine
    t     = beta - mean * s                                        # beta = 0 without affine
    w'    = w * s[out channel]
    b'    = b * s + t                       order "shift"   (b' = t without a conv bias)
          = (b - mean) * s + beta           order "centered"
          = (b - mean) * inv * gamma + beta order "torch"  (torch.nn.utils.fusion; needs div=False)

The result is rounded once from D to the storage dtype (`dtype_out`, default D). The family default is `D=float32,
div=False, order="shift"` (the "core" order: foundationstereo, ppocrv5, bisenet, cnn_kernels). Out channel of a
ConvTranspose weight [Cin, Cout / groups, k...]: g * (Cout / groups) + j for weight[g * (Cin / groups) + i, j];
of a Conv weight [Cout, Cin / groups, k...] and a Linear weight [out, in]: dim 0.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


def bn_scale_shift(  # noqa: PLR0913 - four tensors + eps + switches
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
    *,
    dtype: torch.dtype = torch.float32,
    div: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(s, t)` in `dtype` of an eval BatchNorm: `y = x * s + t` (op order in the module docstring)."""
    v = var.to(dtype) + eps
    one = 1 if gamma is None else gamma.to(dtype)
    s = one / torch.sqrt(v) if div else one * torch.rsqrt(v)
    t = mean.to(dtype) * s
    return s, (-t if beta is None else beta.to(dtype) - t)


def fold_conv_bn(  # noqa: PLR0913, PLR0917 - the BatchNorm's five tensors + eps
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
    *,
    transposed: bool = False,
    groups: int = 1,
    dtype: torch.dtype = torch.float32,
    div: bool = False,
    order: str = "shift",
    dtype_out: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(w', b')` of `BN(conv(x))` as one conv: intermediates in `dtype`, rounded once to `dtype_out` (default `dtype`).

    `transposed`: `weight` is a ConvTranspose weight [Cin, Cout / groups, k...]; `groups` matters only then.
    """
    s, t = bn_scale_shift(gamma, beta, mean, var, eps, dtype=dtype, div=div)
    w = weight.to(dtype)
    if transposed:
        g = groups
        w = (w.reshape(g, w.shape[0] // g, -1, *w.shape[2:]) * s.reshape(g, 1, -1, *[1] * (w.dim() - 2))).reshape(
            weight.shape
        )
    else:
        w = w * s.reshape(-1, *[1] * (w.dim() - 1))
    cb = 0 if bias is None else bias.to(dtype)
    be = 0 if beta is None else beta.to(dtype)
    if order == "centered":
        b = (cb - mean.to(dtype)) * s + be
    elif order == "torch":
        inv = torch.rsqrt(var.to(dtype) + eps)
        b = (cb - mean.to(dtype)) * inv * (1 if gamma is None else gamma.to(dtype)) + be
    else:
        b = t if bias is None else cb * s + t
    out = dtype_out or dtype
    return w.to(out), b.to(out)


def fuse_conv_bn(conv: nn.Module, bn: nn.Module) -> nn.Module:
    """A copy of `conv` with the eval BatchNorm `bn` folded in; bit for bit `torch.nn.utils.fusion.fuse_conv_bn_eval`.

    Arithmetic: the conv weight's dtype, `g * rsqrt`, order "torch" (the module docstring). Conv or ConvTranspose.
    """
    assert not conv.training, "Fusion only for eval!"  # noqa: S101 - as torch's
    assert not bn.training, "Fusion only for eval!"  # noqa: S101
    w, b = fold_conv_bn(
        conv.weight, conv.bias, bn.weight if bn.affine else None, bn.bias if bn.affine else None,  # ty: ignore[invalid-argument-type]
        bn.running_mean, bn.running_var, bn.eps,  # ty: ignore[invalid-argument-type]
        transposed=isinstance(conv, nn.modules.conv._ConvTransposeNd),  # noqa: SLF001
        groups=conv.groups, dtype=conv.weight.dtype, order="torch",  # ty: ignore[invalid-argument-type]
    )  # fmt: skip
    fused = copy.deepcopy(conv)
    fused.weight = nn.Parameter(w.detach(), conv.weight.requires_grad)  # ty: ignore[invalid-argument-type]
    fused.bias = nn.Parameter(b.detach(), conv.weight.requires_grad)  # ty: ignore[invalid-argument-type]
    return fused
