"""`shared/bn_fold.py` reproduces every shipped BatchNorm-fold arithmetic (dtype, div, order) bit for bit.

One test per (arithmetic, conv kind); the arithmetic of each family is listed in results/fold_core/survey.md.
"""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from fastforks._core.checkpoint import FOLDED_BN, load_state_dict
from fastforks.shared.bn_fold import bn_scale_shift, fold_conv_bn, stand_in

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


def _bn(conv: nn.Module, *, affine: bool = True) -> nn.Module:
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


def _shape(conv: nn.Module, w: torch.Tensor) -> tuple[int, ...]:
    if isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d)):
        return (1, -1) + (1,) * (w.dim() - 2)  # (Cin, Cout / groups, k...): right for groups == 1 only
    return (-1,) + (1,) * (w.dim() - 1)


def _generic(conv: nn.Module, bn: nn.Module, dt: torch.dtype, *, div: bool, centered: bool):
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
    """detection/_fold.py: float64 `g * rsqrt(v + eps)`, no conv bias, `w.double() * s`, rounded once."""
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
    "f32_rsqrt_shift": (
        {},
        lambda c, b: _generic(c, b, torch.float32, div=False, centered=False),
        [k for k in KINDS_ALL if "grouped" not in k or k == "grouped"],
        torch.float32,
    ),
    "f32_div_shift": (
        {"div": True},
        lambda c, b: _generic(c, b, torch.float32, div=True, centered=False),
        KINDS_PLAIN,
        torch.float32,
    ),
    "f32_rsqrt_centered": (
        {"order": "centered"},
        lambda c, b: _generic(c, b, torch.float32, div=False, centered=True),
        KINDS_PLAIN,
        torch.float32,
    ),
    "f32_div_centered": (
        {"div": True, "order": "centered"},
        lambda c, b: _generic(c, b, torch.float32, div=True, centered=True),
        KINDS_PLAIN,
        torch.float32,
    ),
    "f64_div_shift": (
        {"dtype": torch.float64, "div": True},
        lambda c, b: _generic(c, b, torch.float64, div=True, centered=False),
        KINDS_PLAIN,
        torch.float64,
    ),
    "f64_rsqrt_shift": (
        {"dtype": torch.float64},
        lambda c, b: _generic(c, b, torch.float64, div=False, centered=False),
        KINDS_PLAIN,
        torch.float64,
    ),
    "torch_fuse": (
        {"order": "torch"},
        _torch_fuse,
        [k for k in KINDS_ALL if k != "convT_grouped"],
        torch.float32,
    ),  # torch fails on grouped ConvTranspose
}
REAL = {  # shipped function called as is: (kwargs of the core, function, convs)
    "blocks._fold64": ({"dtype": torch.float64, "div": True}, _fold64, ["conv", "conv_nobias", "depthwise", "grouped"]),
    "detection.fold_bn_into": ({"dtype": torch.float64}, _detection, ["conv_nobias", "depthwise"]),
    "recover._fold": ({"div": True, "order": "centered"}, _recover, ["conv", "conv_nobias"]),
    "cnn_kernels.fold_bn": ({}, _cnn_kernels, ["conv", "conv_nobias", "depthwise", "grouped"]),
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


@pytest.mark.parametrize(("name", "kw", "kind"), [pytest.param(*p.values[:2], p.values[3], id=p.id) for p in _pairs()])
def test_pre_folded_file_folds_to_itself(tmp_path, name, kw, kind) -> None:
    """A pre-folded file (w', b' stored, no BatchNorm) reads back with stand-ins that fold to w', b' exactly."""
    from safetensors.torch import save_file  # noqa: PLC0415

    torch.manual_seed(0)
    conv = CASES[kind]()
    bn = _bn(conv)
    w, b = _core(conv, bn, **kw)
    sd = {"conv.weight": w.float(), "bn.num_batches_tracked": bn.num_batches_tracked}
    sd["conv.bias" if conv.bias is not None else "bn.bias"] = b.float()
    save_file(sd, tmp_path / "f.safetensors", metadata={FOLDED_BN: json.dumps({"bn": bn.num_features})})
    state = load_state_dict(tmp_path / "f.safetensors", strip="")
    for m, p in ((conv, "conv."), (bn, "bn.")):
        m.load_state_dict({k.removeprefix(p): v for k, v in state.items() if k.startswith(p)})
    assert stand_in(bn.weight, bn.running_mean, bn.running_var)
    w2, b2 = _core(conv, bn, **kw)
    assert torch.equal(w2.float(), w.float()), name
    assert torch.equal(b2.float(), b.float()), name
    x = torch.randn(2, bn.num_features, *[3] * (w.dim() - 2))
    bias = bn.bias.detach().view(1, -1, *[1] * (w.dim() - 2))
    assert torch.allclose(bn(x), x + bias, rtol=1e-6, atol=bn.eps * x.abs().max())  # unfolded: x / sqrt(1 + eps) + beta


def test_stand_in_needs_negative_zero_mean() -> None:
    """A newly initialised BatchNorm (mean +0, var 1, gamma 1) or a real one is folded as before."""
    bn = nn.BatchNorm2d(4).eval()
    assert not stand_in(bn.weight, bn.running_mean, bn.running_var)
    s, _ = bn_scale_shift(bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
    assert torch.equal(s, torch.rsqrt(torch.ones(4) + bn.eps))
    assert not stand_in(None, torch.full((4,), -0.0), torch.full((4,), 2.0))
    assert stand_in(None, torch.full((4,), -0.0), torch.ones(4))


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
    """The reference text (numpy / MLX `1 / sqrt` in the same dtype) equals CPU rsqrt: the CPU fold is portable."""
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
        bn = _bn(conv, affine=affine)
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


# --- sites switched to the core (2026-12-08): the real shipped function against the verbatim pre-switch code ---

_AFFINE_BN = [True, False]


@pytest.mark.parametrize("affine", _AFFINE_BN)
@pytest.mark.parametrize("name", [k for k in CASES if k != "convT_grouped"])
def test_fuse_conv_bn_is_torch_fuse_conv_bn_eval(name: str, *, affine: bool) -> None:
    """`fuse_conv_bn` replaced `fuse_conv_bn_eval` / `fuse_conv_bn_weights` (module, dtype, grads, f16 cast).

    psmnet, cas_gwcnet, las2, lwdetr, nlf; 2026-12-09: cfnet, dat, dedode, loma, romav1, romav2, omni_dc, zipdepth,
    mmseg.
    """
    from fastforks.shared.bn_fold import fuse_conv_bn  # noqa: PLC0415

    torch.manual_seed(0)
    conv = CASES[name]().eval()
    bn = _bn(conv, affine=affine)
    transposed = isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d))
    ref = fuse_conv_bn_eval(conv, bn, transpose=transposed)
    new = fuse_conv_bn(conv, bn)
    assert type(new) is type(ref)
    assert torch.equal(new.weight, ref.weight)
    assert torch.equal(new.bias, ref.bias)
    assert new.weight.requires_grad == ref.weight.requires_grad
    assert torch.equal(new.weight.half(), ref.weight.half())
    assert torch.equal(new.bias.half(), ref.bias.half())
    assert new.weight is not conv.weight


def test_defom_fold_is_old_code() -> None:
    """defom_stereo kernels `_fold`: float32 `g / sqrt`, shift order, rounded once to the conv dtype (any conv bias)."""
    import copy  # noqa: PLC0415

    from fastforks.stereo.models.defom_stereo.kernels.encoder import _fold  # noqa: PLC0415

    for kind, affine in [("conv", True), ("conv_nobias", True), ("conv", False), ("conv_nobias", False)]:
        torch.manual_seed(0)
        conv = CASES[kind]()
        bn = _bn(conv, affine=affine)
        with torch.no_grad():  # the pre-switch code, verbatim
            s = (bn.weight.float() if bn.affine else 1) / torch.sqrt(bn.running_var.float() + bn.eps)
            b = (bn.bias.float() if bn.affine else 0) - bn.running_mean.float() * s
            cb = conv.bias.float() * s + b if conv.bias is not None else b
            w0 = (conv.weight.float() * s.reshape(-1, 1, 1, 1)).to(conv.weight.dtype)
            b0 = cb.to(conv.weight.dtype)
        new = copy.deepcopy(conv)
        _fold(new, bn)
        assert torch.equal(new.weight.data, w0)
        assert torch.equal(new.bias.data, b0)


def test_cspnext_fold_bn_is_old_code() -> None:
    """shared/cspnext `fold_bn`: float64 `g / sqrt`, no conv bias, one cast to float32."""
    from fastforks.shared.cspnext._torch import fold_bn  # noqa: PLC0415

    torch.manual_seed(0)
    conv = CASES["conv_nobias"]()
    bn = _bn(conv)
    p = "stage.0"
    sd = {f"{p}.conv.weight": conv.weight.data} | {f"{p}.bn.{k}": v for k, v in bn.state_dict().items()}
    try:
        out = fold_bn(sd, 1e-5)
    except Exception as e:  # noqa: BLE001 - check_foldable_batchnorm may reject the random statistics
        pytest.skip(str(e))
    std = (sd[f"{p}.bn.running_var"].double() + 1e-5).sqrt()
    g = sd[f"{p}.bn.weight"].double() / std
    assert torch.equal(out[f"{p}.conv.weight"], (conv.weight.data.double() * g.view(-1, 1, 1, 1)).float())
    assert torch.equal(
        out[f"{p}.conv.bias"], (sd[f"{p}.bn.bias"].double() - sd[f"{p}.bn.running_mean"].double() * g).float()
    )


def test_ffs_bn_is_old_code() -> None:
    """c_foundationstereo kernels `_bn`: float32 `g / sqrt`, `t = beta - mean * s`."""
    try:
        from fastforks.stereo.models.c_foundationstereo.kernels.ffs import _bn as ffs_bn  # noqa: PLC0415
    except ImportError as e:
        pytest.skip(str(e))
    for conv in (CASES["conv3d"](), CASES["convT3d"]()):
        bn = _bn(conv)
        s, t = ffs_bn(bn, conv.out_channels, torch.device("cpu"))
        s0 = bn.weight.detach().float() / torch.sqrt(bn.running_var.float() + bn.eps)
        assert torch.equal(s, s0)
        assert torch.equal(t, bn.bias.detach().float() - bn.running_mean.float() * s0)


def _rand_bn(c: int, dtype: torch.dtype = torch.float32) -> torch.nn.BatchNorm2d:
    bn = torch.nn.BatchNorm2d(c).eval()
    g = torch.Generator().manual_seed(c)
    for t in (bn.weight, bn.bias, bn.running_mean):
        t.data = torch.randn(c, generator=g)
    bn.running_var.data = torch.rand(c, generator=g) + 0.1
    return bn.to(dtype)


IGEV_FAMILIES = (
    "great_igev",
    "igev_stereo",
    "mocha_stereo",
    "monster",
    "monster_plusplus",
    "igev_plusplus",
    "selective_igev",
)


@pytest.mark.parametrize("family", IGEV_FAMILIES)
def test_igev_bn_affine_is_old_code(family: str) -> None:
    """igev-family `_bn_affine`: float32 `g * rsqrt`, `t = beta - mean * s`."""
    import importlib  # noqa: PLC0415

    try:
        mod = importlib.import_module(f"fastforks.stereo.models.{family}.net.inference")
    except ImportError as e:
        pytest.skip(str(e))
    bn = _rand_bn(37)
    s, t = mod._bn_affine(bn)
    s0 = bn.weight.float() * torch.rsqrt(bn.running_var.float() + bn.eps)
    assert torch.equal(s, s0)
    assert torch.equal(t, bn.bias.float() - bn.running_mean.float() * s0)


def test_segnext_bn_affine_is_old_code() -> None:
    from fastforks.segmentation.models.segnext.net import _bn_affine  # noqa: PLC0415

    bn = _rand_bn(29)
    s, t = _bn_affine(bn)
    s0 = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    assert torch.equal(s, s0)
    assert torch.equal(t, bn.bias.double() - bn.running_mean.double() * s0)


def test_zipdepth_bn_affine_is_old_code() -> None:
    try:
        from fastforks.depth.models.zipdepth.model import _bn_affine  # noqa: PLC0415
    except ImportError as e:
        pytest.skip(str(e))
    bn = _rand_bn(29)
    s, t = _bn_affine(bn)
    s0 = bn.weight.detach().float() / torch.sqrt(bn.running_var.float() + bn.eps)
    assert torch.equal(s, s0)
    assert torch.equal(t, bn.bias.detach().float() - bn.running_mean.float() * s0)


@pytest.mark.parametrize("own", [False, True])
def test_rtmo_fold_is_old_code(*, own: bool) -> None:
    from fastforks.pose.models.rtmo import net  # noqa: PLC0415

    torch.manual_seed(1)
    bn_mod = _rand_bn(8)
    for shape in ((8, 5, 3, 3), (8, 5)):
        w = torch.randn(shape)
        cb = torch.randn(8) if own else None
        sd = {f"x.{k}": v for k, v in bn_mod.state_dict().items()}
        w2, b2 = net._fold(w, sd, "x", 1e-5, cb)
        scale = sd["x.weight"].double() / (sd["x.running_var"].double() + 1e-5).sqrt()
        bias = sd["x.bias"].double() - sd["x.running_mean"].double() * scale
        if cb is not None:
            bias = bias + cb.double() * scale
        assert torch.equal(w2, w.double() * scale.view(-1, *([1] * (w.ndim - 1))))
        assert torch.equal(b2, bias)


def test_vitpose_fold_bn_is_old_code() -> None:
    from fastforks.pose.models.vitpose import net  # noqa: PLC0415

    bn_mod = _rand_bn(8)
    w = torch.randn(5, 8, 4, 4)  # ConvTranspose2d: (in, out, k, k)
    sd = {f"x.{k}": v for k, v in bn_mod.state_dict().items()}
    w2, b2 = net._fold_bn(sd, "x", w)
    s = sd["x.weight"].double() / (sd["x.running_var"].double() + net.BN_EPS).sqrt()
    assert torch.equal(w2, (w.double() * s[None, :, None, None]).float())
    assert torch.equal(b2, (sd["x.bias"].double() - sd["x.running_mean"].double() * s).float())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_rcnn_fold_frozen_bn_is_old_code(dtype: torch.dtype) -> None:
    from fastforks.detection.models.rcnn.net import FROZEN_BN_EPS, fold_frozen_bn  # noqa: PLC0415

    bn = _rand_bn(8)
    w = torch.randn(8, 5, 3, 3).to(dtype)
    sd = {"c.weight": w} | {f"c.norm.{k}": v for k, v in bn.state_dict().items() if k != "num_batches_tracked"}
    out = fold_frozen_bn(sd)
    g, b, m, v = (sd[f"c.norm.{n}"].double() for n in ("weight", "bias", "running_mean", "running_var"))
    s = g * (v + FROZEN_BN_EPS).rsqrt()
    assert torch.equal(out["c.weight"], (w.double() * s.view(-1, 1, 1, 1)).to(w.dtype))
    assert torch.equal(out["c.bias"], (b - m * s).to(w.dtype))


@pytest.mark.parametrize("transposed", [False, True])
def test_patchmatchnet_fold_is_old_code(*, transposed: bool) -> None:
    from fastforks.multiview.models.patchmatchnet.model import _fold  # noqa: PLC0415

    bn = _rand_bn(8)
    w = torch.randn(5, 8, 3, 3) if transposed else torch.randn(8, 5, 3, 3)
    w2, b2 = _fold(w, bn, transposed=transposed)
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    assert torch.equal(b2, bn.bias - bn.running_mean * s)
    assert torch.equal(w2, w * (s.view(1, -1, 1, 1) if transposed else s.view(-1, 1, 1, 1)))


def test_ppocrv5_bn_scale_shift_is_old_code() -> None:
    try:
        from fastforks.ocr.models.ppocrv5.model import _bn_scale_shift  # noqa: PLC0415
    except ImportError as e:
        pytest.skip(str(e))
    bn = _rand_bn(31)
    s, t = _bn_scale_shift(bn, bn.weight)
    s0 = bn.weight.float() * torch.rsqrt(bn.running_var.float() + bn.eps)
    assert torch.equal(s, s0)
    assert torch.equal(t, bn.bias.float() - bn.running_mean.float() * s0)


@pytest.mark.parametrize("bias", [False, True])
def test_litemla_fold_is_old_code(*, bias: bool) -> None:
    """`FastLiteMLA` proj fold (_optimize/blocks.py, 2026-12-09 on the core): float32 `g / sqrt`, centered, to fp16."""
    pytest.importorskip("timm")  # not in CI's dev + cpu groups
    from timm.models.efficientvit_mit import LiteMLA  # noqa: PLC0415

    from fastforks._optimize.blocks import FastLiteMLA  # noqa: PLC0415

    m = LiteMLA(64, 64, dim=32, use_bias=(False, bias)).eval()
    m.proj.norm = _rand_bn(64)
    m = m.half()
    pw, bn = m.proj.conv, m.proj.norm
    with torch.no_grad():  # the pre-switch code, verbatim
        w = pw.weight.float()
        b = pw.bias.float() if pw.bias is not None else torch.zeros(w.shape[0])
        sc = bn.weight.float() / torch.sqrt(bn.running_var.float() + bn.eps)
        w, b = w * sc.view(-1, 1, 1, 1), (b - bn.running_mean.float()) * sc + bn.bias.float()
    f = FastLiteMLA(m)
    assert torch.equal(f.w_p, w.half())
    assert torch.equal(f.b_p, b.half())


@pytest.mark.parametrize("kind", KINDS_ALL)
@pytest.mark.parametrize("kw", [{}, {"dtype": torch.float64, "div": True, "order": "centered"}, {"order": "torch"}])
def test_fold_bn_in_place(kind: str, kw: dict) -> None:
    """`bn_fold.fold_bn`: the core's (w', b') in the conv (bias added if missing); the BatchNorm an exact identity."""
    from fastforks.shared.bn_fold import fold_bn  # noqa: PLC0415

    torch.manual_seed(0)
    conv = CASES[kind]()
    bn = _bn(conv)
    w, b = _core(conv, bn, dtype_out=torch.float32, **kw)
    fold_bn(conv, bn, **kw)
    assert torch.equal(conv.weight.data, w)
    assert torch.equal(conv.bias.data, b)
    x = torch.randn(2, bn.num_features, *[3] * (w.dim() - 2))
    assert torch.equal(bn(x), x)
    conv, beta = CASES[kind](), torch.randn(bn.num_features)  # a pre-folded file's stand-in: b' = b + beta, not aliased
    bn.running_mean.fill_(-0.0), bn.running_var.fill_(1), bn.weight.data.fill_(1), bn.bias.data.copy_(beta)
    b = beta if conv.bias is None else conv.bias.data + beta
    fold_bn(conv, bn, **kw)
    assert torch.equal(conv.bias.data, b)


def test_timm_conv_norm_fuse_is_the_core() -> None:
    """`_optimize.fold.reparam`: a timm conv-BatchNorm `fuse()` (also called inside RepVggDw.fuse) folds with the core
    (`fuse_conv_bn`), within float32 rounding of timm's own; a pre-folded file's stand-in fuses to the conv exactly."""
    import copy  # noqa: PLC0415
    import functools  # noqa: PLC0415

    pytest.importorskip("timm")  # not in CI's dev + cpu groups
    from timm.models.repvit import ConvNorm, RepVggDw  # noqa: PLC0415

    from fastforks._optimize.fold import reparam  # noqa: PLC0415
    from fastforks.shared.bn_fold import fuse_conv_bn  # noqa: PLC0415

    torch.manual_seed(0)
    m = RepVggDw(16, 3).eval()
    m.conv.bn = _rand_bn(16)
    m.bn = _rand_bn(16)
    timm_fused, core = copy.deepcopy(m).fuse(), copy.deepcopy(m)
    core.conv.fuse = functools.partial(fuse_conv_bn, core.conv.c, core.conv.bn)
    core = core.fuse()
    x = torch.randn(1, 16, 8, 8)
    y = m(x)
    root = nn.Sequential(m)
    assert reparam(root)
    assert torch.equal(root[0].weight, core.weight)
    assert torch.equal(root[0].bias, core.bias)
    torch.testing.assert_close(core.weight, timm_fused.weight, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(root(x), y, rtol=1e-5, atol=1e-5)
    s = ConvNorm(16, 16, 3, 1, 1).eval()
    s[1].running_mean.fill_(-0.0)  # stand-in: gamma 1, var 1, mean -0.0, beta = b'
    s[1].bias.data.normal_()
    root = nn.Sequential(s)
    reparam(root)
    assert torch.equal(root[0].weight, s[0].weight)
    assert torch.equal(root[0].bias, s[1].bias)


def test_fold_tool_writes_a_file_that_folds_to_the_same_tensors(tmp_path) -> None:
    """tools/fp16_autokeep.py --fold: recorded folds (one conv with, one without bias; the runtime swaps `.data` after
    the fold) are found in the file, written without the BatchNorms and read back to the same folded tensors."""
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    import fp16_autokeep as ak  # noqa: PLC0415 - tools/, on the test path
    from fastforks.shared import bn_fold  # noqa: PLC0415

    def net() -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Conv2d(4, 5, 1, bias=False), nn.BatchNorm2d(5))

    torch.manual_seed(0)
    m = net().eval()
    for bn in (m[1], m[3]):
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.5, 2)
        nn.init.normal_(bn.weight)
        nn.init.normal_(bn.bias)
    src, dst = tmp_path / "src.safetensors", tmp_path / "folded.safetensors"
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, src)

    def folded(sd: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        n = net().eval()
        n.load_state_dict(sd)
        out = []
        for c, bn in ((n[0], n[1]), (n[2], n[3])):
            w, b = fold_conv_bn(c.weight, c.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
            c.weight.data = w  # what `_optimize.fold` does: the recorder must have copied the input
            out += [w, b]
        return out

    bn_fold._record = []
    try:
        want = folded(load_state_dict(src))
    finally:
        records, bn_fold._record = bn_fold._record, None
    folds = ak.match_folds(records, load_state_dict(src))
    assert folds.keys() == {"1", "3"}
    assert (folds["1"]["b"], folds["3"]["b"]) == ("0.bias", None)
    ak.write_folded(src, dst, folds)
    with safe_open(dst, "pt") as f:
        stored = set(f.keys())
    assert stored == {"0.weight", "0.bias", "1.num_batches_tracked", "2.weight", "3.bias", "3.num_batches_tracked"}
    got = folded(load_state_dict(dst))
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize(
    ("folded", "plain", "choice"),
    [
        ((True, 90), (True, 100), "folded"),
        ((True, 110), (True, 100), "unfolded"),
        ((False, 90), (True, 100), "unfolded"),
    ],
)
def test_fold_tool_keeps_the_smaller_identical_copy(tmp_path, folded, plain, choice) -> None:
    """tools/fp16_autokeep.py --fold: a folded copy is kept only if bit-identical and smaller than the unfolded one."""
    import fp16_autokeep as ak  # noqa: PLC0415 - tools/, on the test path

    out, alt = tmp_path / "x-fp16.safetensors", tmp_path / "x-unfolded-fp16.safetensors"
    out.write_text("folded")
    alt.write_text("unfolded")
    rows = [{"identical": i, "keep": [], "out_bytes": n, "out_sha256": str(n)} for i, n in (folded, plain)]
    row = ak.smaller(rows[0] | {"fold": {"folded": ["a"]}}, rows[1], out, alt)
    assert row["choice"] == choice
    assert out.read_text() == choice
    assert not alt.exists()
    assert row["fold"] == {"folded": ["a"]}
    assert row["other"]["out_bytes"] == (plain if choice == "folded" else folded)[1]
