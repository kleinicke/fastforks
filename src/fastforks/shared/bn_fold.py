"""The one BatchNorm-folding arithmetic (fastforks): eval BatchNorm -> per-channel (scale, shift) -> folded conv.

Every platform (torch, MLX, numpy) must fold bit-identically within a family, so folded weights can be stored and
shared. This module is the reference; which BatchNorm goes into which conv stays per family (discovery), only the
arithmetic is shared. The families do NOT share one arithmetic (float32 or float64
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

Pre-folded files: a weight file with the metadata `fastforks_folded_bn` stores w' and b' of these folds and leaves out
the BatchNorms; the reader (`fastforks._core.checkpoint`) puts back stand-ins, gamma 1, running_var 1 and running_mean
-0.0 (negative zero: a trained or newly initialised BatchNorm never has it). For a stand-in `s = 1` exactly and every
order gives `w' = w`, `b' = b + beta`, so the runtime fold is a no-op and a folded file gives the same tensors as the
fold of the original file (an unfolded stand-in computes `x / sqrt(1 + eps) + beta`: within eps / 2).
"""

from __future__ import annotations

import copy
import itertools
import re
from typing import Any, TypeVar, cast

import torch
from torch import nn

_record: list[dict[str, object]] | None = None  # tools/fp16_autokeep.py --fold: every `fold_conv_bn` call is appended


def stand_in(gamma: torch.Tensor | None, mean: torch.Tensor, var: torch.Tensor) -> bool:
    """Whether a BatchNorm is a pre-folded file's stand-in (module docstring): mean -0.0, var 1, gamma 1."""
    return (
        bool(torch.signbit(mean).all())
        and not bool(mean.any())
        and bool((var == 1).all())
        and (gamma is None or bool((gamma == 1).all()))
    )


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
    if stand_in(gamma, mean, var):
        return torch.ones_like(v), v.new_zeros(v.shape) if beta is None else beta.to(dtype, copy=True)  # no alias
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
    elif order == "torch" and not stand_in(gamma, mean, var):
        inv = torch.rsqrt(var.to(dtype) + eps)
        b = (cb - mean.to(dtype)) * inv * (1 if gamma is None else gamma.to(dtype)) + be
    else:
        b = t if bias is None else cb * s + t
    out = dtype_out or dtype
    w, b = w.to(out), b.to(out)
    if _record is not None:
        keep = [None if t is None else t.detach().to("cpu", copy=True) for t in (weight, bias, gamma, beta, mean, var)]
        out_ = tuple(t.detach().to("cpu", copy=True) for t in (w, b))
        _record.append({"in": tuple(keep), "out": out_})  # copies: callers swap .data or update in place
    return w, b


_Conv = nn.modules.conv._ConvNd  # noqa: SLF001 - Conv and ConvTranspose
_BN = nn.modules.batchnorm._BatchNorm  # noqa: SLF001
_C = TypeVar("_C", bound=_Conv)


def _running_stats(bn: _BN) -> tuple[torch.Tensor, torch.Tensor]:
    """An eval BatchNorm's `(running_mean, running_var)`; folding needs tracked statistics."""
    return cast("torch.Tensor", bn.running_mean), cast("torch.Tensor", bn.running_var)


def fuse_conv_bn(conv: _C, bn: _BN) -> _C:
    """A copy of `conv` with the eval BatchNorm `bn` folded in; bit for bit `torch.nn.utils.fusion.fuse_conv_bn_eval`.

    Arithmetic: the conv weight's dtype, `g * rsqrt`, order "torch" (the module docstring). Conv or ConvTranspose.
    """
    assert not conv.training, "Fusion only for eval!"  # noqa: S101 - as torch's
    assert not bn.training, "Fusion only for eval!"  # noqa: S101
    w, b = fold_conv_bn(
        conv.weight, conv.bias, bn.weight if bn.affine else None, bn.bias if bn.affine else None,
        *_running_stats(bn), bn.eps,
        transposed=isinstance(conv, nn.modules.conv._ConvTransposeNd),  # noqa: SLF001
        groups=conv.groups, dtype=conv.weight.dtype, order="torch",
    )  # fmt: skip
    fused = copy.deepcopy(conv)
    fused.weight = nn.Parameter(w.detach(), conv.weight.requires_grad)
    fused.bias = nn.Parameter(b.detach(), conv.weight.requires_grad)
    return fused


def fold_batchnorms(net: torch.nn.Module) -> None:
    """Fold each eval BatchNorm2d into the conv before it: in a `Sequential`, or `bnN` / `normN` behind `convN`."""
    for mod in list(net.modules()):
        named = [(re.sub("^(bn|norm)", "conv", n), n) for n, _ in mod.named_children()]
        in_order = list(itertools.pairwise(mod._modules)) if isinstance(mod, torch.nn.Sequential) else []  # noqa: SLF001
        for a, b in named + in_order:
            conv, bn = getattr(mod, a, None), getattr(mod, b)
            if isinstance(conv, torch.nn.Conv2d) and isinstance(bn, torch.nn.BatchNorm2d):
                fold_bn(conv, bn)
                setattr(mod, b, torch.nn.Identity())


def fold_bn(conv: _Conv, bn: _BN, **arith: Any) -> None:  # noqa: ANN401 - fold_conv_bn's keywords
    """Fold the eval BatchNorm `bn` into the conv (or ConvTranspose) before it, in place; `bn` is then a no-op.

    `arith`: `fold_conv_bn`'s `dtype` / `div` / `order` (default: the core arithmetic); the result is stored in the conv
    weight's dtype (call before the fp16 cast). The conv then outputs the BatchNorm's scale: an unnormalised conv output
    can exceed float16 where the normalised one does not, also when `conv_ep` applies the BatchNorm in its epilogue (the
    raw conv is stored as float16 first). `bn` becomes mean 0, var 1 - eps, gamma 1, beta 0: an identity in PyTorch, and
    scale 1 / shift 0 for a kernel fusion that still reads it (`bn_scale_shift`).
    """
    w, b = fold_conv_bn(
        conv.weight, conv.bias, bn.weight, bn.bias, *_running_stats(bn), bn.eps,
        transposed=isinstance(conv, nn.modules.conv._ConvTransposeNd), groups=conv.groups,  # noqa: SLF001
        dtype_out=conv.weight.dtype, **arith,
    )  # fmt: skip
    with torch.no_grad():
        conv.weight.copy_(w)
    conv.bias = nn.Parameter(b)
    for name, v in (("running_mean", 0.0), ("running_var", 1.0 - bn.eps), ("weight", 1.0), ("bias", 0.0)):
        if getattr(bn, name) is not None:  # no weight and bias without `affine`
            getattr(bn, name).data.fill_(v)
