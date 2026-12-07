"""`shared/bn_fold.py` reproduces every shipped BatchNorm-fold arithmetic (dtype, div, order) bit for bit.

One test per (arithmetic, conv kind); the arithmetic of each family is listed in results/fold_core/survey.md.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from fastforks.shared.bn_fold import bn_scale_shift, fold_conv_bn

CASES = {  # name: (module factory, input channels)
    "conv": lambda: nn.Conv2d(6, 10, 3, padding=1),
    "conv_nobias": lambda: nn.Conv2d(6, 10, 3, bias=False),
    "depthwise": lambda: nn.Conv2d(10, 10, 3, groups=10, bias=False),
    "grouped": lambda: nn.Conv2d(8, 12, 3, groups=4),
    "conv3d": lambda: nn.Conv3d(4, 6, 3, bias=False),
    "convT": lambda: nn.ConvTranspose2d(6, 10, 4, stride=2),
    "convT_nobias": lambda: nn.ConvTranspose2d(6, 10, 4, stride=2, bias=False),
    "convT_grouped": lambda: nn.ConvTranspose2d(8, 12, 3, groups=4),
    "convT3d": lambda: nn.ConvTranspose3d(4, 6, 3, bias=False),
}


def _bn(conv: nn.Module, affine: bool = True) -> nn.Module:
    n = conv.out_channels
    bn = (nn.BatchNorm3d if isinstance(conv, (nn.Conv3d, nn.ConvTranspose3d)) else nn.BatchNorm2d)(n, affine=affine)
    g = torch.Generator().manual_seed(n)
    bn.running_mean.copy_(torch.randn(n, generator=g) * 3)
    bn.running_var.copy_(torch.rand(n, generator=g) * 4 + 1e-3)
    if affine:
        bn.weight.data.copy_(torch.randn(n, generator=g) * 2)
        bn.bias.data.copy_(torch.randn(n, generator=g))
    return bn.eval()


def _core(conv: nn.Module, bn: nn.Module, **kw):
    return fold_conv_bn(
        conv.weight.data, None if conv.bias is None else conv.bias.data,
        bn.weight.data if bn.affine else None, bn.bias.data if bn.affine else None,
        bn.running_mean, bn.running_var, bn.eps,
        transposed=isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d)), groups=conv.groups, **kw,
    )  # fmt: skip


def _shape(conv: nn.Module, w: torch.Tensor, groups_ok: bool = False) -> tuple[int, ...]:
    if isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d)):
        return (1, -1) + (1,) * (w.dim() - 2)  # (Cin, Cout / groups, k...): right for groups == 1 only
    return (-1,) + (1,) * (w.dim() - 1)


def _generic(conv: nn.Module, bn: nn.Module, dt: torch.dtype, div: bool, centered: bool):
    """Verbatim op order of the shipped folds (foundationstereo, _optimize/fold, defom, raft_stereo, recover, ...)."""
    g, beta, m, v = (t.to(dt) for t in (bn.weight.data, bn.bias.data, bn.running_mean, bn.running_var))
    s = g / torch.sqrt(v + bn.eps) if div else g * torch.rsqrt(v + bn.eps)
    w = conv.weight.data.to(dt) * s.view(_shape(conv, conv.weight))
    cb = conv.bias.data.to(dt) if conv.bias is not None else torch.zeros_like(s)
    return w, ((cb - m) * s + beta if centered else cb * s + (beta - m * s))


def _torch_fuse(conv: nn.Module, bn: nn.Module):
    f = fuse_conv_bn_eval(conv.eval(), bn, transpose=isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d)))
    return f.weight.data, f.bias.data


def _fold64(conv: nn.Module, bn: nn.Module):
    from fastforks._optimize.blocks import _fold64 as f  # noqa: PLC0415

    return f(conv, bn)


def _detection(conv: nn.Module, bn: nn.Module):
    """detection/_fold.py: float64 `g * rsqrt(v + eps)`, no conv bias, `w.double() * s` rounded once to the weight dtype."""
    from fastforks.detection._fold import fold_bn_into  # noqa: PLC0415

    sd = {f"bn.{k}": v for k, v in bn.state_dict().items()} | {"conv.weight": conv.weight.data}
    out = fold_bn_into(sd, "bn", "conv", bn.eps)
    return out["conv.weight"], out["conv.bias"]


def _recover(conv: nn.Module, bn: nn.Module):
    from fastforks.flow.models.recover.model import _fold  # noqa: PLC0415

    _fold(conv, bn)
    return conv.weight.data, conv.bias.data


def _cnn_kernels(conv: nn.Module, bn: nn.Module):
    from fastforks.shared.cnn_kernels import fold_bn  # noqa: PLC0415

    fold_bn(conv, bn)
    return conv.weight.data, conv.bias.data


# name: (kwargs of the core, shipped arithmetic, convs it is defined for, intermediate dtype of its result)
KINDS_ALL = list(CASES)
KINDS_PLAIN = ["conv", "conv_nobias", "depthwise", "grouped", "conv3d"]
VARIANTS = {
    "f32_rsqrt_shift": (dict(), lambda c, b: _generic(c, b, torch.float32, False, False),
                        [k for k in KINDS_ALL if "grouped" not in k or k == "grouped"], torch.float32),
    "f32_div_shift": (dict(div=True), lambda c, b: _generic(c, b, torch.float32, True, False), KINDS_PLAIN, torch.float32),
    "f32_rsqrt_centered": (dict(order="centered"), lambda c, b: _generic(c, b, torch.float32, False, True),
                           KINDS_PLAIN, torch.float32),
    "f32_div_centered": (dict(div=True, order="centered"), lambda c, b: _generic(c, b, torch.float32, True, True),
                         KINDS_PLAIN, torch.float32),
    "f64_div_shift": (dict(dtype=torch.float64, div=True), lambda c, b: _generic(c, b, torch.float64, True, False),
                      KINDS_PLAIN, torch.float64),
    "f64_rsqrt_shift": (dict(dtype=torch.float64), lambda c, b: _generic(c, b, torch.float64, False, False),
                        KINDS_PLAIN, torch.float64),
    "torch_fuse": (dict(order="torch"), _torch_fuse, [k for k in KINDS_ALL if k != "convT_grouped"], torch.float32),  # torch fails on grouped ConvTranspose
}
REAL = {  # shipped function called as is: (kwargs of the core, function, convs)
    "blocks._fold64": (dict(dtype=torch.float64, div=True), _fold64, ["conv", "conv_nobias", "depthwise", "grouped"]),
    "detection.fold_bn_into": (dict(dtype=torch.float64), _detection, ["conv_nobias", "depthwise"]),
    "recover._fold": (dict(div=True, order="centered"), _recover, ["conv", "conv_nobias"]),
    "cnn_kernels.fold_bn": (dict(), _cnn_kernels, ["conv", "conv_nobias", "depthwise", "grouped"]),
}


def _pairs():
    for name, (kw, fn, kinds, dt) in VARIANTS.items():
        for kind in kinds:
            yield pytest.param(name, kw, fn, kind, dt, id=f"{name}-{kind}")


@pytest.mark.parametrize(("name", "kw", "fn", "kind", "dt"), list(_pairs()))
def test_variant_bit_identical(name, kw, fn, kind, dt) -> None:
    torch.manual_seed(0)
    conv = CASES[kind]()
    bn = _bn(conv)
    w0, b0 = fn(conv, bn)
    w, b = _core(conv, bn, **kw)
    assert torch.equal(w, w0.to(dt)), name
    assert torch.equal(b, b0.to(dt)), name
    for out in (torch.float32, torch.float16):  # one final rounding
        wo, bo = _core(conv, bn, dtype_out=out, **kw)
        assert torch.equal(wo, w0.to(out))
        assert torch.equal(bo, b0.to(out))


@pytest.mark.parametrize("name", list(REAL))
@pytest.mark.parametrize("kind", ["conv", "conv_nobias", "depthwise", "grouped"])
def test_real_shipped_function(name: str, kind: str) -> None:
    kw, fn, kinds = REAL[name]
    if kind not in kinds:
        pytest.skip("not defined for this conv")
    torch.manual_seed(0)
    conv = CASES[kind]()
    bn = _bn(conv)
    w, b = _core(conv, bn, **kw)  # before the shipped fold edits the conv in place
    w0, b0 = fn(conv, bn)
    out = torch.float32
    assert torch.equal(w.to(out), w0.to(out)), name
    assert torch.equal(b.to(out), b0.to(out)), name


def test_rsqrt_is_one_over_sqrt_on_cpu() -> None:
    """The reference text (numpy / MLX `1 / sqrt` in the same dtype) equals torch CPU rsqrt: the CPU fold is portable."""
    import numpy as np  # noqa: PLC0415

    for dt in (np.float32, np.float64):
        x = (np.random.default_rng(0).random(200000) * 4 + 1e-3).astype(dt)
        assert np.array_equal(torch.rsqrt(torch.from_numpy(x)).numpy(), dt(1) / np.sqrt(x))


@pytest.mark.parametrize("name", list(CASES))
def test_equals_eval_bn(name: str) -> None:
    """Semantics: the folded conv equals conv -> eval BatchNorm (also grouped ConvTranspose, no affine)."""
    torch.manual_seed(1)
    for affine in (True, False):
        conv = CASES[name]().eval()
        bn = _bn(conv, affine)
        w, b = _core(conv, bn)
        x = torch.randn(2, conv.in_channels, *([9] * (3 if "3d" in name else 2)))
        with torch.no_grad():
            ref = bn(conv(x))
            conv.weight.copy_(w)
            conv.bias = nn.Parameter(b)
            y = conv(x)
        torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-4)


def test_scale_shift_formula() -> None:
    bn = _bn(nn.Conv2d(3, 7, 1))
    s, t = bn_scale_shift(bn.weight.data, bn.bias.data, bn.running_mean, bn.running_var, bn.eps)
    s0 = bn.weight.data * torch.rsqrt(bn.running_var + bn.eps)
    assert torch.equal(s, s0)
    assert torch.equal(t, bn.bias.data - bn.running_mean * s0)
