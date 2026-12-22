"""Randomized kernel ops against plain PyTorch (GPU): seeded random shapes (odd sizes, sizes off the 8 / 16 / 32 tiles,
the smallest valid size, batch 1 and 2), layouts (channel slices, strided views) and value ranges (unit, near-zero,
large, negative offsets).

`FASTFORKS_FUZZ_SEEDS=n` runs n seeds per op (default 3: one per value range). The tail errors of every case (max and
p99.9 of |got - ref| relative to max |ref|) are recorded as test properties (`--junitxml`) and, with
`FASTFORKS_FUZZ_LOG=<file>`, appended there as JSON lines; the half-accumulate paths (CUTLASS fp16-accumulate convs,
cuDNN fp16-accumulate convs, flash64 `hh`) report them per magnitude.
"""

from __future__ import annotations

import json
import math
import os
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks._core.cards import Io
from fastforks._core.half import cublas_gemms
from fastforks._core.preprocess import resize_crop, resize_crop_scale_kernel, scale
from fastforks._optimize import cnn, conv_ops, ops
from fastforks.kernels import (
    affine_silu,
    cudnn_hacc,
    dw_conv,
    fastbb,
    group_silu,
    halo_conv,
    nf4,
    norm_act,
    ocr_levels,
    resize_cat,
    resize_cat_px,
    seg_up,
    soma_fit,
    sr_norm,
    torch_resize,
    vol_norm,
)
from fastforks.ocr import _crop, _runner
from fastforks.shared import cnn_kernels
from fastforks.shared.pil_resize import pil_bicubic, pil_bilinear, pil_passes
from fastforks.stereo.models.las2 import kernels as las2_kernels

pytestmark = pytest.mark.gpu
CL = torch.channels_last
SEEDS = range(int(os.environ.get("FASTFORKS_FUZZ_SEEDS", "3")))
MAGS = (1.0, 1e-3, 1e3)  # value range per seed (seed % 3): unit, near-zero, large
FVM_ACT = {  # fvm act codes (`fastforks._optimize.ops`)
    0: lambda v: v,
    1: F.relu,
    2: F.relu6,
    3: F.silu,
    4: F.hardswish,
    5: F.gelu,
    6: lambda v: F.gelu(v, approximate="tanh"),
}
CNN_ACT = {"none": lambda v: v, "relu": F.relu, "relu6": F.relu6, "silu": F.silu, "gelu": F.gelu}


@pytest.fixture
def dev():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize(("batch", "channels", "height", "width"), [(1, 32, 53, 37), (2, 192, 127, 103)])
def test_affine_silu_fp16_rounding(dev, batch, channels, height, width):
    """Keep the FP16 rounding point between the affine transform and SiLU."""
    x = _randn(_gen(473), batch, channels, height, width).to(device=dev, dtype=torch.float16, memory_format=CL)
    variance, mean = torch.var_mean(x, dim=(2, 3), keepdim=True, unbiased=False)
    inverse_std = (variance.float() + 1e-5).rsqrt()
    scale, bias = inverse_std.half(), (-mean.float() * inverse_std).half()
    expected = x.clone(memory_format=CL)
    F.silu(torch.addcmul(bias, expected, scale, out=expected), inplace=True)
    actual = affine_silu.apply_(x, scale, bias)
    assert actual is x
    assert torch.equal(actual.permute(0, 2, 3, 1).view(torch.int16), expected.permute(0, 2, 3, 1).view(torch.int16))


def _rng(seed: int, name: str) -> random.Random:
    return random.Random(f"{name}:{seed}")  # noqa: S311 - test shapes


def _randn(g: torch.Generator, *shape: int, mag: float = 1.0, offset: float = 0.0) -> torch.Tensor:
    return torch.randn(shape, generator=g) * mag + offset * mag


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _cmp(  # noqa: PLR0913 - the pair, its tolerance and scale, and what to record
    record, name: str, got: torch.Tensor, ref: torch.Tensor, rel: float, *, pre=None, **info: object
) -> None:
    """|got - ref| <= rel * max |pre| + one fp16 subnormal step; records the tail errors.

    `pre`: the reference before a clamping activation (relu6 of 1e3-sized sums), else `ref` sets the scale.
    """
    got, ref = got.float().cpu(), ref.float().cpu()
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert torch.isfinite(got).all() == torch.isfinite(ref).all(), "non-finite values differ"
    scale = max((ref if pre is None else pre).abs().max().item(), 1e-30)
    diff = (got - ref).abs().flatten()
    err = diff / scale
    q = err.numel()
    p999 = err.sort().values[min(q - 1, math.ceil(0.999 * q) - 1)].item() if q else 0.0
    row = {"op": name, "max_rel": err.max().item() if q else 0.0, "p999_rel": p999, "scale": scale, **info}
    record(name, json.dumps(row))
    if log := os.environ.get("FASTFORKS_FUZZ_LOG"):
        with open(log, "a", encoding="utf-8") as f:  # noqa: PTH123
            f.write(json.dumps(row) + "\n")
    assert q == 0 or ((diff - 2**-24).clamp(min=0) / scale).max().item() <= rel, row


def _half_cl(t: torch.Tensor, dev: torch.device) -> torch.Tensor:
    return t.to(dev).half().contiguous(memory_format=CL)


# --- fvm_conv (generic graphs: arbitrary shapes from user models) -----------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_depthwise9(dev, seed, record_property):
    """PP-OCRv6's depthwise 9x9 (stride 1, padding 4) on NCHW fp16 maps, off its 64x32 tiles, with and without bias."""
    r, g, mag = _rng(seed, "depthwise9"), _gen(seed), MAGS[seed % 3]
    n, c, h, w = r.choice((1, 2)), r.randint(1, 40), r.randint(1, 75), r.randint(1, 140)
    x = _randn(g, n, c, h, w, mag=mag).to(dev).half()
    wt, b = (_randn(g, c, 1, 9, 9) / 9).to(dev).half(), _randn(g, c, mag=mag).to(dev).half()
    for bias in (None, b):
        ref = F.conv2d(x.float(), wt.float(), None if bias is None else bias.float(), padding=4, groups=c)
        _cmp(record_property, "depthwise9", ocr_levels.depthwise9(x, wt, bias), ref, 2e-3, shape=[n, c, h, w])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("act", ["none", "relu", "gelu", "residual"])
def test_ocr_bias_act(dev, seed, act):
    """The 1x1-conv epilogues act(y + bias[c]) equal PyTorch's fp16 add + activation bit for bit (vector and odd HW)."""
    r, g, mag = _rng(seed, f"bias_{act}"), _gen(seed), MAGS[seed % 3]
    for hw in (8 * r.randint(1, 300), r.randint(1, 999)):
        n, c = r.choice((1, 6)), r.randint(1, 70)
        y, b = _randn(g, n, c, 1, hw, mag=mag).to(dev).half(), _randn(g, c, mag=mag).to(dev).half()
        res = _randn(g, n, c, 1, hw, mag=mag).to(dev).half()
        ref = y + b.reshape(1, c, 1, 1)
        ref = {"none": ref, "relu": F.relu(ref), "gelu": F.gelu(ref), "residual": ref + res}[act]
        got = ocr_levels.bias_act(y.clone(), b, act, res if act == "residual" else None)
        assert torch.equal(got, ref), (act, n, c, hw)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_se_gate(dev, seed):
    """The SE gate equals fp16 1x1 relu, 1x1 and hardsigmoid (fp32 sums, each step rounded; odd C and R)."""
    r, g = _rng(seed, "se_gate"), _gen(seed)
    n, c, k = r.choice((1, 6)), r.randint(1, 700), r.randint(1, 180)
    m, w1, b1 = (_randn(g, *s).to(dev).half() for s in ((n, c, 1, 1), (k, c, 1, 1), (k,)))
    w2, b2 = _randn(g, c, k, 1, 1).to(dev).half(), _randn(g, c).to(dev).half()
    h = (m.flatten(1).float() @ w1.flatten(1).float().T).half().add(b1).relu()
    z = (h.float() @ w2.flatten(1).float().T).half().add(b2)
    ref = (z * (1 / 6) + 0.5).clamp(0, 1).view(n, c, 1, 1)
    got = ocr_levels.se_gate(m, w1, b1, w2, b2, 1 / 6, 0.5)
    torch.testing.assert_close(got, ref, rtol=0, atol=4e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_se_scale(dev, seed):
    """The SE scale (+ residual) equals `x * s + r` bit for bit: channels-last, NCHW, fallback, upsampled r."""
    r, g = _rng(seed, "se_scale"), _gen(seed)
    n, c, hgt, wid = r.choice((1, 3)), r.choice((8, 24, 96, 7)), r.randint(1, 40), r.choice((8, 16, 33))
    x, s = _randn(g, n, c, hgt, wid).to(dev).half(), _randn(g, n, c, 1, 1).to(dev).half()
    for m in (x, x.contiguous(memory_format=torch.channels_last)):
        got = ocr_levels.se_scale(m, s)
        assert torch.equal(got, m * s), (n, c, hgt, wid)
        assert got.stride() == m.stride()
    m, k = x.contiguous(memory_format=torch.channels_last), r.randint(0, 2) if hgt >= 4 else 0  # r at 1 / 2**k
    res = _randn(g, n, c, hgt, wid).to(dev).half().contiguous(memory_format=torch.channels_last)
    low = res[:, :, : hgt >> k, : wid >> k].contiguous(memory_format=torch.channels_last)
    up = F.interpolate(low, scale_factor=1 << k, mode="nearest") if k else low
    full = m[:, :, : up.shape[2], : up.shape[3]].contiguous(memory_format=torch.channels_last)
    assert torch.equal(ocr_levels.se_scale(m, s, res), m * s + res)
    assert torch.equal(ocr_levels.se_scale(full, None, low, k), full + up), (n, c, hgt, wid, k)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_depthwise_nhwc(dev, seed):
    """The NHWC depthwise conv equals fvm_conv's `dwconv` (+ `affine_act`) bit for bit, also into a channel slice.

    Every `DW_TAPS` kernel (K 3/5/7/9, row stride 2 at K 5), act none / relu / hardswish, bias or not, odd sizes.
    """
    r, g = _rng(seed, "depthwise_nhwc"), _gen(seed)
    k, sh, sw = r.choice(sorted(ocr_levels.DW_TAPS))
    c, act, aff = r.choice((8, 24, 96, 256)), r.choice((0, 1, 4)), r.random() < 0.5
    n, hgt, wid, pad = r.choice((1, 2)), r.randint(k, 50), r.randint(k, 70), r.choice((0, k // 2))
    x = _randn(g, n, c, hgt, wid).to(dev).half().contiguous(memory_format=CL)
    w = (_randn(g, k, k, c) / k).to(dev).half()
    b = None if r.random() < 0.3 else _randn(g, c).to(dev).half()
    fa, fc = (r.uniform(0.5, 2), r.uniform(-1, 1)) if aff else (1.0, 0.0)
    ref = conv_ops.dwconv(x, w, b, (sh, sw), (pad, pad), act)
    if aff:
        ref = conv_ops.affine_act(ref, torch.full((c,), fa, device=dev), torch.full((c,), fc, device=dev), 0)
    kw = {"stride": (sh, sw), "affine": (fa, fc) if aff else None}
    got = ocr_levels.depthwise_nhwc(x, w, b, (pad, pad), act, **kw)
    assert torch.equal(got, ref), (n, c, hgt, wid, k, sh, pad, act, aff)
    assert got.is_contiguous(memory_format=CL)
    wide = torch.zeros(n, c + 8, *ref.shape[2:], dtype=x.dtype, device=dev).contiguous(memory_format=CL)
    assert ocr_levels.depthwise_nhwc(x, w, b, (pad, pad), act, out=wide[:, 8:], **kw) is not None
    assert torch.equal(wide[:, 8:], ref)
    assert not wide[:, :8].any()
    bf = None if b is None else b.float()
    conv = F.conv2d(x.float(), w.float().permute(2, 0, 1).unsqueeze(1), bf, (sh, sw), pad, 1, c)
    conv = FVM_ACT[act](conv) * fa + fc
    torch.testing.assert_close(got.float(), conv, rtol=2e-3, atol=4e-3 * conv.abs().max().item())
    assert ocr_levels.depthwise_nhwc(x[:, :6].contiguous(memory_format=CL), w, b, (pad, pad), act) is None


@pytest.mark.parametrize("seed", SEEDS)
def test_dw_conv(dev, seed):
    """dw_conv equals fvm_conv's `dwconv` (+ an fp16 `add_` of the shift) bit for bit: every K / stride / vec / tw,
    act none / relu / silu, odd sizes, channel-slice input and output."""
    r, g, mag = _rng(seed, "dw_conv"), _gen(seed), MAGS[seed % 3]
    k, st = r.choice(dw_conv._KS), r.choice(dw_conv._STRIDES)
    c, act, pad = 2 * r.randint(1, 140), r.choice((0, 1, 3)), r.choice((0, k // 2))
    n, hgt, wid = r.choice((1, 2)), r.randint(k, 45), r.randint(k, 60)
    wide = _randn(g, n, c + 6, hgt, wid, mag=mag).to(dev).half().contiguous(memory_format=CL)
    w = (_randn(g, k, k, c) / k).to(dev).half()
    b = None if r.random() < 0.3 else _randn(g, c, mag=mag).to(dev).half()
    shift = r.choice((None, r.uniform(-1, 1)))
    for x in (wide[:, :c].contiguous(memory_format=CL), wide[:, 6:]):
        assert dw_conv.supported(x, w, (st, st), (pad, pad))
        c8 = -(-c // 8) * 8  # fvm_conv needs C % 8 == 0: zero channels added, then dropped
        xp = F.pad(x, (0, 0, 0, 0, 0, c8 - c)).contiguous(memory_format=CL)
        bp = None if b is None else F.pad(b, (0, c8 - c))
        ref = conv_ops.dwconv(xp, F.pad(w, (0, c8 - c)), bp, (st, st), (pad, pad), act)[:, :c]
        if shift is not None:
            ref = ref.add_(shift)
        ld = dw_conv._pixel_ld(x)
        for vec in (v for v in dw_conv._VECS if c % v == ld % v == x.storage_offset() % v == 0):
            for tw in dw_conv._TWS:
                got = dw_conv.dwconv(x, w, b, (st, st), (pad, pad), act, shift, vec=vec, tw=tw)
                assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (n, c, hgt, wid, k, st, vec, tw)
        out = torch.zeros(n, c + 4, *ref.shape[2:], dtype=x.dtype, device=dev).contiguous(memory_format=CL)
        dw_conv.dwconv(x, w, b, (st, st), (pad, pad), act, shift, out=out[:, 4:])
        assert torch.equal(out[:, 4:].view(torch.int16), ref.view(torch.int16))
        assert not out[:, :4].any()


@pytest.mark.parametrize("seed", SEEDS)
def test_dw7_layer_norm(dev, seed):
    """dw_conv's 7 x 7 depthwise conv + LayerNorm (every ConvNeXt width) equals `dwconv` then an fp32 LayerNorm within
    fp16 rounding: batch 1 / 2, odd sizes down to 1 x 1, channel-slice input; NCHW input is refused."""
    r, g, mag = _rng(seed, "dw7_ln"), _gen(seed), MAGS[seed % 3]
    c, n, hgt, wid = r.choice(dw_conv.LN_CHANNELS), r.choice((1, 2)), r.randint(1, 30), r.randint(1, 41)
    wide = _randn(g, n, c + 8, hgt, wid, mag=mag).to(dev).half().contiguous(memory_format=CL)
    w = (_randn(g, 7, 7, c) / 7).to(dev).half()
    b, lw, lb = (_randn(g, c, mag=m).to(dev).half() for m in (mag, 1.0, 1.0))
    for x in (wide[:, :c].contiguous(memory_format=CL), wide[:, 8:]):
        conv = dw_conv.dwconv(x, w, b, (1, 1), (3, 3)).permute(0, 2, 3, 1).float()
        ref = F.layer_norm(conv, (c,), lw.float(), lb.float(), 1e-6)
        got = dw_conv.dw7_layer_norm(x, w, b, lw, lb, 1e-6)
        assert got.shape == (n, hgt, wid, c)
        assert got.is_contiguous()
        torch.testing.assert_close(got.float(), ref, rtol=2e-3, atol=2e-3 * ref.abs().max().item())
    if hgt > 1 and wid > 1:
        with pytest.raises(ValueError, match="channels-last"):
            dw_conv.dw7_layer_norm(wide[:, :c].contiguous(), w, b, lw, lb, 1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_halo_conv(dev, seed):
    """halo_conv's 3 x 3 convs have the bits of `conv_fused` (order 0, residual, every act) and `gconv2` (order 1):
    C = K in 32 / 48, odd sizes off the 16 x 24 tile, channel-slice input and output."""
    r, g, mag = _rng(seed, "halo_conv"), _gen(seed), MAGS[seed % 3]
    c, n, hgt, wid = r.choice((32, 48)), r.choice((1, 2)), r.randint(1, 37), r.randint(2, 53)
    wide = _half_cl(_randn(g, n, c + 8, hgt, wid, mag=mag), dev)
    wt = _half_cl(_randn(g, c, c, 3, 3) / math.sqrt(9 * c), dev)
    b = _randn(g, c, mag=mag).to(dev).half() if r.random() < 0.8 else None
    res = _half_cl(_randn(g, n, c, hgt, wid, mag=mag), dev)
    for x in (wide[:, :c].contiguous(memory_format=CL), wide[:, 8:]):
        assert halo_conv.supported(x, wt, (1, 1), (1, 1))
        for act in (r.randrange(7), 1):
            for rr in (None, res):
                ref = conv_ops.conv_fused(x, wt, b, rr, [1, 1], [1, 1], act)
                assert torch.equal(halo_conv.conv3(x, wt, b, rr, act, 0).view(torch.int16), ref.view(torch.int16))
            a1 = min(act, 4)  # gconv2's acts
            ref = ops.gconv2(x, wt, b, (1, 1), (1, 1), 1, a1)
            assert torch.equal(halo_conv.conv3(x, wt, b, None, a1, 1).view(torch.int16), ref.view(torch.int16))
        out = torch.zeros(n, c + 16, hgt, wid, dtype=x.dtype, device=dev).contiguous(memory_format=CL)
        halo_conv.conv3(x, wt, b, res, 1, 0, out=out[:, 8 : 8 + c])
        ref = conv_ops.conv_fused(x, wt, b, res, [1, 1], [1, 1], 1)
        assert torch.equal(out[:, 8 : 8 + c].view(torch.int16), ref.view(torch.int16))
        assert not out[:, :8].any()
        assert not out[:, 8 + c :].any()
    with pytest.raises(ValueError, match="residual"):
        halo_conv.conv3(x, wt, b, res, 1, 1)


@pytest.mark.parametrize("seed", SEEDS)
def test_halo_conv_up_add(dev, seed):
    """halo_conv's `up_add` has the bits of HRNet's fuse-layer chain (`cnn.add_upsampled` / plain adds, then ReLU):
    1 .. 4 terms with scales 1 / 2 / 4 / 8, channel-slice maps, NaN and -0 through the ReLU as torch's."""
    r, g, mag = _rng(seed, "up_add"), _gen(seed), MAGS[seed % 3]
    c, n, h, w = r.choice((8, 32, 48, 96)), r.choice((1, 2)), 8 * r.randint(1, 9), 8 * r.randint(1, 9)
    scales = tuple(r.choice((1, 2, 4, 8)) for _ in range(r.randint(1, halo_conv.UP_TERMS)))
    a = _half_cl(_randn(g, n, c + 8, h, w, mag=mag), dev)[:, 8:]
    terms = [_half_cl(_randn(g, n, c, h // s, w // s, mag=mag), dev) for s in scales]
    terms[0] = _half_cl(_randn(g, n, c + 16, h // scales[0], w // scales[0], mag=mag), dev)[:, 8 : 8 + c]
    a[0, 0, 0, 0] = float("nan")
    a[0, 1, 0, 0] = -0.0
    for t in terms:
        t[0, 1, 0, 0] = -0.0
    assert halo_conv.up_add_supported(a, tuple(terms), scales)
    v = a
    for t, s in zip(terms, scales, strict=True):
        v = cnn.add_upsampled(v, t, s) if s > 1 else v + t
    for relu in (False, True):
        ref = torch.relu(v) if relu else v
        got = halo_conv.up_add(a, tuple(terms), scales, relu)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert not halo_conv.up_add_supported(a, (terms[0][:, :, :, :-1],), (scales[0],))


@pytest.mark.parametrize("seed", SEEDS)
def test_halo_conv_ep(dev, seed):
    """`cnn_kernels.use_halo`: `conv_ep` runs halo_conv with the float32 bias. Without residual the bits of the CUTLASS
    narrow kernel (`cnn_kernels.conv_fused`); with a residual (batch 2) close to the float32 conv."""
    r, g, mag = _rng(seed, "halo_conv_ep"), _gen(seed), MAGS[seed % 3]
    c, hgt, wid = r.choice((32, 48)), r.randint(1, 37), r.randint(2, 53)
    conv = torch.nn.Conv2d(c, c, 3, padding=1)
    with torch.no_grad():
        conv.weight.copy_(_randn(g, c, c, 3, 3) / math.sqrt(9 * c))
        conv.bias.copy_(_randn(g, c, mag=mag))
    model = torch.nn.Sequential(conv).to(dev)
    cnn_kernels.prepare_generic(model, dev)
    cnn_kernels.fuse_narrow(model, 32)
    assert cnn_kernels.use_halo(model, dev) == 1
    x = _half_cl(_randn(g, 1, c, hgt, wid, mag=mag), dev)
    for act in (cnn_kernels.ACT["none"], cnn_kernels.ACT["relu"]):
        ref = cnn_kernels.conv_fused(conv, x, None, conv._bias32, act)
        assert torch.equal(cnn_kernels.conv_ep(conv, x, act=act).view(torch.int16), ref.view(torch.int16))
    x, res = (_half_cl(_randn(g, 2, c, hgt, wid, mag=mag), dev) for _ in range(2))
    ref = F.conv2d(x.float(), conv.weight.float(), conv._bias32, padding=1) + res.float()
    got = cnn_kernels.conv_ep(conv, x, r=res).float()
    torch.testing.assert_close(got, ref, rtol=5e-3, atol=5e-3 * ref.abs().max().item())


@pytest.mark.parametrize("seed", SEEDS)
def test_halo_conv_pre(dev, seed):
    """`halo_conv.conv3(pre=stats)` (InstanceNorm + SiLU on the input tiles) has the bits of group_silu's pass, then
    conv3: batch 1-2, residual or not, odd sizes; a constant channel (x = mean: the u = 0 division path) and one with an
    outlier (u < -41: the 1 + exp(-u) > 2^60 path)."""
    r, g, mag = _rng(seed, "halo_conv_pre"), _gen(seed), MAGS[seed % 3]
    c, eps = halo_conv.PRE_CHANNELS, 1e-5
    norm = torch.nn.GroupNorm(c, c, eps).to(dev, torch.float16)
    norm.weight.data.fill_(1)
    norm.bias.data.zero_()
    wt = _half_cl(_randn(g, c, c, 3, 3) / math.sqrt(9 * c), dev)
    b = _randn(g, c, mag=mag).to(dev)
    for n, hgt, wid in ((1, r.randint(1, 45), r.randint(2, 60)), (2, 41, r.randint(50, 60))):  # 41 x 50: u < -45
        x = _randn(g, n, c, hgt, wid, mag=mag, offset=0.3)
        x[:, 0] = 0.5
        x[:, 1] = 0.0
        x[:, 1, 0, 0] = -1000.0
        x = _half_cl(x, dev)
        res = _half_cl(_randn(g, n, c, hgt, wid, mag=mag), dev) if n == 2 else None
        ref = halo_conv.conv3(group_silu.group_silu(norm, x, inplace=False), wt, b, res, 0, 0)
        got = halo_conv.conv3(x, wt, b, res, 0, 0, pre=group_silu.group_stats(x, c, eps))
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (n, hgt, wid)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same dtype, shape, strides and bits (float32 / float16)."""
    i = torch.int32 if a.dtype == torch.float32 else torch.int16
    return a.dtype == b.dtype and a.stride() == b.stride() and torch.equal(a.view(i), b.view(i))


@pytest.mark.parametrize("seed", SEEDS)
def test_norm_act(dev, seed):
    """norm_act.group_silu equals group_silu.group_silu bit for bit, in and out of place: GroupNorm and one group per
    channel, batch 1-2, 8-2048 channels, a map over L2, the fallbacks (channels % 8, misaligned) and NCHW (raises)."""
    r, g, mag = _rng(seed, "norm_act"), _gen(seed), MAGS[seed % 3]
    cases = [(r.choice((1, 2)), 8 * r.randint(1, 256), r.randint(1, 90), r.randint(1, 90)) for _ in range(6)]
    cases += [(1, 512, 180, 184), (1, 12, 9, 7)]
    for n, c, h, w in cases:
        groups = r.choice([d for d in (1, 2, 8, 32, c // 8, c) if d and c % d == 0])
        norm = torch.nn.GroupNorm(groups, c).to(dev, torch.float16)
        norm.weight.data, norm.bias.data = (_randn(g, c).to(dev, torch.float16) for _ in range(2))
        x = _randn(g, n, c, h, w + 1, mag=mag, offset=0.3).to(dev, torch.float16)
        views = [x[..., :w].contiguous(memory_format=CL)]
        with pytest.raises(ValueError, match="channels-last"):  # as group_silu
            norm_act.group_silu(norm, x[..., :w].contiguous(), inplace=False)
        flat = torch.empty(n * c * h * w + 1, device=dev, dtype=torch.float16)
        views.append(flat[1:].view(n, h, w, c).permute(0, 3, 1, 2).copy_(views[0]))  # 2-byte aligned
        for v in views:
            ref = group_silu.group_silu(norm, v, inplace=False)
            assert _same(norm_act.group_silu(norm, v, inplace=False), ref), (n, c, h, w, groups, v.stride())
            y, ref = v.clone(memory_format=CL), v.clone(memory_format=CL)  # the clones are aligned
            group_silu.group_silu(norm, ref, inplace=True)
            assert norm_act.group_silu(norm, y, inplace=True) is y
            assert _same(y, ref), ("inplace", n, c, h, w, groups, v.stride())


@pytest.mark.parametrize("seed", SEEDS)
def test_resize_cat_px(dev, seed):
    """resize_cat_px.resize_cat equals resize_cat.resize_cat bit for bit: batch 1-2, 8-512 channels on either side, up
    and down by any ratio (1-pixel sides), U-Net 2x steps, and the fallbacks (channels % 8, misaligned, NCHW)."""
    r, g, mag = _rng(seed, "resize_cat_px"), _gen(seed), MAGS[seed % 3]
    cases = [
        (r.choice((1, 2)), 8 * r.randint(1, 64), 8 * r.randint(1, 64), *(r.randint(1, 120) for _ in range(4)))
        for _ in range(6)
    ]
    cases += [(1, 64, 64, 80, 80, 160, 160), (1, 16, 16, 17, 9, 33, 18), (2, 12, 6, 7, 5, 13, 11)]
    for n, c, k, h, w, oh, ow in cases:
        x = _randn(g, n, c, h, w, mag=mag, offset=0.3).to(dev, torch.float16).contiguous(memory_format=CL)
        skip = _randn(g, n, k, oh, ow, mag=mag).to(dev, torch.float16).contiguous(memory_format=CL)
        flat = torch.empty(n * k * oh * ow + 2, device=dev, dtype=torch.float16)
        moved = flat[2:].view(n, oh, ow, k).permute(0, 3, 1, 2).copy_(skip)  # 4-byte aligned (resize_cat needs 4)
        for a, b in ((x, skip), (x, moved), (x.contiguous(), skip)):
            got = resize_cat_px.resize_cat(a, b)
            assert got.is_contiguous(memory_format=CL)
            assert _same(got, resize_cat.resize_cat(a, b)), (n, c, k, h, w, oh, ow, b.stride())


@pytest.mark.parametrize("seed", SEEDS)
def test_torch_resize(dev, seed):
    """torch_resize equals F.interpolate (bilinear, antialiased bilinear) bit for bit, float32 and float16, up and down
    (odd sizes, 1-pixel sides, same size); the resize of a min-max normalised map, the min-max of a resized map and
    u2net's / isnet's network inputs (`norm_cl`, `bilinear_cl`) and the classification input (`resize_crop`) as in
    torch."""
    r, g, mag = _rng(seed, "torch_resize"), _gen(seed), MAGS[seed % 3]
    tiny = 1e-8
    for _ in range(6):
        n, c = r.choice((1, 2)), r.randint(1, 3)
        ih, iw = r.randint(1, 600), r.randint(1, 600)
        oh, ow = r.choice((ih, r.randint(max(1, ih // 29), 600))), r.randint(max(1, iw // 29), 600)  # aa: < 31x
        for dt in (torch.float32, torch.float16):
            x = _randn(g, n, c, ih, iw, mag=mag, offset=-0.5 * mag).to(dev, dt)
            ref = F.interpolate(x, (oh, ow), mode="bilinear", align_corners=False)
            assert _same(torch_resize.bilinear(x, (oh, ow)), ref), (n, c, ih, iw, oh, ow, dt)
            assert torch_resize.antialias_supported(x, (oh, ow))
            ref = F.interpolate(x, (oh, ow), mode="bilinear", align_corners=False, antialias=True)
            assert _same(torch_resize.antialias(x, (oh, ow)), ref), ("aa", n, c, ih, iw, oh, ow, dt)
            xf = x.float()
            lo, hi = xf.amin((1, 2, 3), keepdim=True), xf.amax((1, 2, 3), keepdim=True)
            ref = F.interpolate((xf - lo) / (hi - lo).clamp_min(tiny), (oh, ow), mode="bilinear", align_corners=False)
            got = torch_resize.bilinear(x, (oh, ow), norm=torch_resize.minmax(x, tiny))
            assert _same(got, ref), ("norm", n, c, ih, iw, oh, ow, dt)
            y = F.interpolate(x[:, :1].float(), (oh, ow), mode="bilinear", align_corners=False)
            lo, hi = y.amin((1, 2, 3), keepdim=True), y.amax((1, 2, 3), keepdim=True)
            got = torch_resize.bilinear_minmax(x[:, :1].contiguous(), (oh, ow), tiny)
            assert _same(got, (y - lo) / (hi - lo).clamp_min(tiny)), ("minmax after", n, ih, iw, oh, ow, dt)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    img = _randn(g, 2, 3, r.randint(320, 900), r.randint(320, 900)).abs().to(dev)
    part = torch.empty((2, torch_resize.blocks((320, 320))), device=dev)
    got = torch_resize.norm_cl(torch_resize.antialias(img, (320, 320), part), part, tiny, mean, std)
    x = F.interpolate(img, (320, 320), mode="bilinear", align_corners=False, antialias=True)
    x = x / x.amax((1, 2, 3), keepdim=True).clamp_min(tiny)
    m, sd = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (mean, std))
    assert _same(got, ((x - m) / sd).half().contiguous(memory_format=CL))
    oh, ow = r.randint(1, 1100), r.randint(1, 1100)  # isnet's input
    x = F.interpolate(img, (oh, ow), mode="bilinear", align_corners=False)
    assert _same(torch_resize.bilinear_cl(img, (oh, ow), mean, std), ((x - m) / sd).half().contiguous(memory_format=CL))
    for _ in range(3):  # classification input: antialiased bilinear / bicubic resize, centre crop, value map
        crop = r.choice((0, 224, 299, 384))
        io = Io(
            input=r.choice(("imagenet", "0-255", "0-1")),
            resize=r.choice((crop, crop + 11, crop + 32)) or r.randint(100, 400),
            crop=crop,
            interpolation=r.choice(("bilinear", "bicubic")),
        )
        x = (_randn(g, r.choice((1, 2)), 3, r.randint(60, 1400), r.randint(60, 1400)) * 0.3 + 0.5).to(dev)
        got = resize_crop_scale_kernel(x, io, torch_resize)
        assert got is None or _same(got, scale(resize_crop(x, io), io).contiguous()), (io, x.shape)
        # Patch-aligned features use the entire non-square destination, even with a classifier crop on the card.
        target = (224, 336)
        got = resize_crop_scale_kernel(x, io, torch_resize, target=target)
        ref = F.interpolate(x, target, mode=io.interpolation, antialias=True)
        if io.interpolation == "bicubic":
            ref = ref.clamp(0, 1)
        assert got is None or _same(got, scale(ref, io)), (io, x.shape)
        assert resize_crop_scale_kernel(x, io, torch_resize, target=tuple(x.shape[-2:])) is None


@pytest.mark.parametrize("seed", SEEDS)
def test_torch_resize_pil(dev, seed):
    """torch_resize `pil_cl` equals the torch Pillow resize of uint8 levels and the RT-DETR / DETR / R-CNN input steps
    after it (`/ 255` float16, the float32 affine, BGR minus the mean into a zero-padded tensor) bit for bit."""
    r, g = _rng(seed, "torch_resize_pil"), _gen(seed)
    for cubic in (False, True):  # RT-DETR input: Pillow's two passes from uint8 levels, / 255, float16 channels-last
        iw = r.randint(8, 900)
        ih = r.choice((r.randint(8, 900), 3 * iw + 50))  # the second: vertical pass first
        oh, ow = r.randint(32, 700), r.randint(32, 700)
        x = torch.randint(0, 256, (r.choice((1, 2)), 3, ih, iw), generator=g, dtype=torch.uint8).to(dev)
        passes = pil_passes(x.shape, (oh, ow), dev, cubic=cubic)
        levels = (pil_bicubic if cubic else pil_bilinear)(x, (oh, ow))
        ref = levels.div(255).half().contiguous(memory_format=CL)
        got = torch_resize.pil_cl(x, passes)
        assert got is None or _same(got, ref), (cubic, x.shape, oh, ow)
        aff = torch.rand(6, generator=g).mul_(8).sub_(4).to(dev)  # DETR: * 1 / std + (-mean / std), float32
        ref = torch.addcmul(aff[3:].view(1, 3, 1, 1), ref, aff[:3].view(1, 3, 1, 1), out=torch.empty_like(ref))
        got = torch_resize.pil_cl(x, passes, affine=aff)
        assert got is None or _same(got, ref), (cubic, x.shape)
        mean, ph, pw = torch.rand(3, generator=g).mul_(255).to(dev), oh + r.randint(0, 31), ow + r.randint(0, 31)
        out = torch.zeros((x.shape[0], 3, ph, pw), device=dev, dtype=torch.half).contiguous(memory_format=CL)
        ref = out.clone()  # R-CNN: BGR minus the mean into the zero-padded input
        torch.sub(levels.flip(1), mean.view(1, 3, 1, 1), out=ref[:, :, :oh, :ow])
        got = torch_resize.pil_cl(x, passes, minus_bgr=mean, out=out)
        assert got is None or _same(got, ref), (cubic, x.shape, ph, pw)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_conv_small(dev, seed):
    """The few-channel direct conv matches an fp32 conv (stride 1/2, zero pads before, the far side by bounds, act)."""
    r, g = _rng(seed, "conv_small"), _gen(seed)
    ci, co, k = r.choice(
        ((3, 24, 3), (3, 64, 3), (3, 48, 3), (3, 16, 3), (3, 8, 3), (24, 12, 2), (12, 24, 2), (5, 8, 1))
    )
    st, pad, act = r.choice((1, 2)), r.randint(0, k - 1), r.choice((0, 1, 5))
    n, hgt, wid = r.choice((1, 2)), r.randint(k, 41), r.randint(k, 57)
    p, q = (hgt + pad - k) // st + 1 + r.randint(0, 1), (wid + pad - k) // st + 1 + r.randint(0, 1)  # far pad 0 or more
    x = _randn(g, n, ci, hgt, wid).to(dev).half().contiguous(memory_format=CL)
    w = (_randn(g, co, ci, k, k) / k).to(dev).half().contiguous(memory_format=CL)
    b = None if r.random() < 0.3 else _randn(g, co).to(dev).half()
    got = ocr_levels.conv_small(x, w, b, stride=(st, st), pad=(pad, pad), out=(p, q), act=act)
    far = ((q - 1) * st + k - wid - pad, (p - 1) * st + k - hgt - pad)
    xp = F.pad(x.float(), (pad, max(far[0], 0), pad, max(far[1], 0)))
    ref = FVM_ACT[act](F.conv2d(xp, w.float(), None if b is None else b.float(), st))[:, :, :p, :q]
    assert got.is_contiguous(memory_format=CL)
    torch.testing.assert_close(got.float(), ref, rtol=2e-3, atol=2e-3 * ref.abs().max().item())
    assert (
        ocr_levels.conv_small(x, w[:6].contiguous(memory_format=CL), None, stride=(1, 1), pad=(0, 0), out=(1, 1), act=0)
        is None
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_db_head(dev, seed):
    """The fused DB head tail matches fp32 conv transposes (2x2/2 + bias + relu, 2x2/2 to one map + bias, sigmoid)."""
    r, g = _rng(seed, "db_head"), _gen(seed)
    c = m = r.choice((16, 24, 32, 64))
    n, hgt, wid = r.choice((1, 2)), r.randint(1, 37), r.randint(1, 53)
    x = _randn(g, n, c, hgt, wid).to(dev).half().contiguous(memory_format=CL)
    wt1, b1 = (_randn(g, c, m, 2, 2) / c**0.5).to(dev).half(), _randn(g, m).to(dev).half()
    wt2, b2 = (_randn(g, m, 1, 2, 2) / m**0.5).to(dev).half(), _randn(g, 1, 1, 1, 1).to(dev).half()
    w1 = wt1.permute(2, 3, 1, 0).reshape(4 * m, c, 1, 1).contiguous()  # `fvm_convt`'s [(i, j, m), C, 1, 1]
    got = ocr_levels.db_head(x, w1, b1.repeat(4), wt2, b2)
    mid = F.conv_transpose2d(x.float(), wt1.float(), b1.float(), 2).relu().half().float()
    ref = torch.sigmoid(F.conv_transpose2d(mid, wt2.float(), None, 2) + b2.float())
    torch.testing.assert_close(got.float(), ref, rtol=0, atol=2e-3)
    assert ocr_levels.db_head(x[:, :12].contiguous(memory_format=CL), w1[:, :12], b1.repeat(4), wt2, b2) is None


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_softmax_best(dev, seed):
    """The fused CTC tail matches `softmax(x + bias).max(-1)`: same index (first of ties), value within one fp16 ulp."""
    r, g = _rng(seed, "softmax_best"), _gen(seed)
    c, rows = r.choice((5, 37, 1001, 6906)), r.randint(1, 9)
    x = (_randn(g, 2, rows, c) * 4).to(dev).half()
    x[0, 0, 1::3] = x[0, 0].max()  # exact ties: the first one wins
    x = x[..., r.randint(0, 1) :]  # an unaligned row start
    b = None if r.random() < 0.5 else _randn(g, x.shape[-1]).to(dev).half()
    p, k = ocr_levels.softmax_best(x, b)
    ref_p, ref_k = F.softmax(x if b is None else x + b, -1).max(-1)
    assert torch.equal(k, ref_k)
    torch.testing.assert_close(p, ref_p.float(), rtol=1e-3, atol=0)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_cat_nhwc(dev, seed):
    """The channels-last concat equals `torch.cat` of nearest-upsampled (or 2 x 2 SAME max-pooled) maps bit for bit
    (cropped views, C % 8 != 0, extra free channels)."""
    r, g = _rng(seed, "cat_nhwc"), _gen(seed)
    n, hgt, wid = r.choice((1, 2)), 8 * r.randint(1, 12), 8 * r.randint(1, 12)
    xs, shifts = [], []
    for k in range(r.randint(1, 4)):
        c, s = r.choice((8, 24, 64, 12 if k == 3 else 16)), r.randint(-1, 3)
        u = max(s, 0)
        x = _randn(g, n, c, (hgt >> u) + 1, (wid >> u) + 1).to(dev).half().contiguous(memory_format=torch.channels_last)
        xs.append(x[:, :, : hgt >> u, : wid >> u] if r.random() < 0.5 else x[:, :, 1:, 1:])
        shifts.append(s)
    pool = lambda x: F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=-math.inf), 2, 1)  # noqa: E731
    ref = torch.cat(
        [
            pool(x) if s < 0 else F.interpolate(x, scale_factor=1 << s, mode="nearest")
            for x, s in zip(xs, shifts, strict=True)
        ],
        1,
    )
    extra = r.choice((0, 0, 16))
    got = ocr_levels.cat_nhwc(xs, shifts, extra)
    assert torch.equal(got[:, : ref.shape[1]], ref), (n, hgt, wid, shifts, extra, [x.shape for x in xs])
    assert got.shape[1] == ref.shape[1] + extra
    assert got.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_warp_crops(dev, seed):
    """The one-launch text-line crops equal `_crop.crop_quads` (OpenCV warpPerspective cubic) bit for bit.

    Rotated, skewed, tall and border-crossing quads (BORDER_REPLICATE), 1 and 3 channels.
    """
    r, g = _rng(seed, "warp_crops"), _gen(seed)
    hgt, wid = r.randint(20, 300), r.randint(20, 500)
    quads = []
    for _ in range(r.randint(1, 12)):
        cx, cy, a = r.uniform(-10, wid + 10), r.uniform(-10, hgt + 10), r.uniform(-0.6, 0.6) + r.choice((0, 1.57))
        lw, lh = r.uniform(4, wid / 2), r.uniform(3, 40)
        d = [(-lw, -lh), (lw, -lh), (lw, lh), (-lw, lh)]
        ca, sa = np.cos(a), np.sin(a)
        quads.append([(cx + x * ca - y * sa + r.uniform(-2, 2), cy + x * sa + y * ca) for x, y in d])
    src, sizes = _crop.crop_sources(np.asarray(quads, np.float32))
    keep = [i for i, (h, w) in enumerate(sizes) if h > 0 and w > 0]
    src, sizes = src[keep], [sizes[i] for i in keep]
    for c in (3, 1):
        img = torch.randint(0, 256, (c, hgt, wid), generator=g, dtype=torch.uint8).to(dev)
        ref, got = _crop.crop_quads(img, src, sizes), _crop.crop_quads_kernel(img, src, sizes)
        assert len(ref) == len(got)
        for a, b in zip(ref, got, strict=True):
            assert torch.equal(a, b), (c, a.shape)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_min_labels(dev, seed):
    """Union-find component labels equal `components`' min-label passes (8-connected; noise, blobs, thin lines)."""
    r, g = _rng(seed, "min_labels"), _gen(seed)
    h, w = r.randint(1, 200), r.randint(1, 300)
    noise = torch.rand(h, w, generator=g) < r.choice((0.05, 0.4, 0.6))  # 0.6: one huge maze-like component
    blobs = F.max_pool2d((torch.rand(1, 1, h, w, generator=g) < 0.01).float(), 7, 1, 3)[0, 0] > 0
    for m in (noise, blobs | noise & (torch.rand(h, w, generator=g) < 0.3)):
        mask = m.to(dev)
        ys, xs = mask.nonzero(as_tuple=True)
        assert torch.equal(ocr_levels.min_labels(mask), _runner._min_labels(mask, ys, xs)), (h, w)


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_rec_lines(dev, seed):
    """Recogniser batches in one launch equal `rec_batches`' per-line OpenCV resize (identity, 2x, any strides).

    The float16 outputs (NCHW and channels-last) equal `.to(torch.float16)` of the float32 batch.
    """
    r, g = _rng(seed, "rec_lines"), _gen(seed)
    sizes = [(48, 300), (96, 600), (1, 1), (5, 900), (300, 40)]
    sizes += [(r.randint(1, 120), r.randint(1, 3000)) for _ in range(9)]
    flat = torch.randint(0, 256, (3, sum(h * w for h, w in sizes)), generator=g, dtype=torch.uint8).to(dev)
    crops = [c.view(3, h, w) for c, (h, w) in zip(flat.split([h * w for h, w in sizes], 1), sizes, strict=True)]
    crops += [crops[3].transpose(1, 2), crops[5].flip(2)]  # strided views
    for batch in (6, 16):
        want = list(_runner.rec_batches(crops, batch))
        got = list(_runner.rec_batches(crops, batch, ocr_levels.rec_lines))
        for (i, a), (j, b) in zip(want, got, strict=True):
            assert i == j
            assert torch.equal(a, b), i
            ws = [_runner.rec_width(*crops[k].shape[1:])[0] for k in i]
            half = a.half()
            assert torch.equal(ocr_levels.rec_lines([crops[k] for k in i], ws, a.shape[-1], torch.float16), half), i
            cl = ocr_levels.rec_lines([crops[k] for k in i], ws, a.shape[-1], torch.float16, channels_last=True)
            assert cl.is_contiguous(memory_format=torch.channels_last), i
            assert torch.equal(cl, half), i


@pytest.mark.parametrize("seed", SEEDS)
def test_ocr_det_page(dev, seed):
    """The detector input in one launch equals `det_input(...).to(dtype)` (resize up / down, identity, 2x, strides)."""
    r, g = _rng(seed, "det_page"), _gen(seed)
    sizes = [(64, 64), (128, 96), (1080, 1920), (r.randint(1, 400), r.randint(1, 400))]
    for h, w in sizes:
        page = torch.randint(0, 256, (1, 3, h, w), generator=g, dtype=torch.uint8).to(dev)
        for bgr in (page, page.flip(1), page.transpose(2, 3)):
            for size in (_runner.det_size(*bgr.shape[-2:]), (bgr.shape[2] // 2, bgr.shape[3] // 2), bgr.shape[2:]):
                if min(size) < 1:
                    continue
                want = _cv2_det_input(bgr, size)
                for dtype in (torch.float16, torch.float32):
                    got = ocr_levels.det_page(bgr, size, _runner.DET_MEAN, _runner.DET_STD, dtype)
                    assert torch.equal(got, want.to(dtype)), (h, w, size, dtype)
                got = ocr_levels.det_page(bgr, size, _runner.DET_MEAN, _runner.DET_STD, torch.half, channels_last=True)
                assert got.is_contiguous(memory_format=torch.channels_last), (h, w, size)
                assert torch.equal(got, want.half()), (h, w, size)


def _cv2_det_input(bgr: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`_runner.det_input` at any output size."""
    from fastforks.detection._cv2_resize import cv2_linear  # noqa: PLC0415

    x = cv2_linear(bgr, *size).float()
    for c in range(3):
        x[:, c].mul_(1.0 / 255.0 / _runner.DET_STD[c]).add_(-_runner.DET_MEAN[c] / _runner.DET_STD[c])
    return x


@pytest.mark.parametrize("seed", SEEDS)
def test_fvm_conv_fused(dev, seed, record_property):
    """act(conv + bias (+ residual)) on CUTLASS (fp16 accumulate), incl. the 8-channel stem and a channel slice."""
    rng, g, mag = _rng(seed, "conv_fused"), _gen(seed), MAGS[seed % 3]
    for case in range(6):
        n, c, k = rng.choice((1, 2)), 8 * rng.randint(1, 12), 8 * rng.randint(1, 10)
        if case == 0:
            c, k = 8, rng.choice((8, 16))  # stem_c8
        r = rng.choice((1, 3, 5, 7))
        st, pad = rng.choice((1, 2)), rng.choice((0, r // 2))
        h, w = rng.randint(max(1, r - 2 * pad), 37), rng.randint(max(1, r - 2 * pad), 41)
        act = rng.randrange(7)
        sliced = case == 1 and c > 8
        xb = _half_cl(_randn(g, n, c + (8 if sliced else 0), h, w, mag=mag, offset=rng.choice((0.0, -0.5))), dev)
        x = xb[:, 8:] if sliced else xb  # a channel slice: read in place
        wt = _half_cl(_randn(g, k, c, r, r) / math.sqrt(c * r * r), dev)
        b = _randn(g, k, mag=mag).to(dev).half() if rng.random() < 0.7 else None
        p, q = (h + 2 * pad - r) // st + 1, (w + 2 * pad - r) // st + 1
        res = _half_cl(_randn(g, n, k, p, q, mag=mag), dev) if c > 8 and rng.random() < 0.5 else None
        got = conv_ops.conv_fused(x, wt, b, res, [pad, pad], [st, st], act)
        ref = F.conv2d(x.float(), wt.float(), None if b is None else b.float(), st, pad)
        pre = ref + (0 if res is None else res.float())
        _cmp(
            record_property,
            "fvm conv_fused",
            got,
            FVM_ACT[act](pre),
            2e-2,
            pre=pre,
            mag=mag,
            shape=[n, c, h, w, k, r, st, pad, act],
        )


@pytest.mark.parametrize(
    ("case", "want"),
    [
        ((64, 128, 240, 3, False), 8),
        ((128, 128, 80, 3, True), 7),
        ((256, 256, 40, 3, False), 2),
        ((256, 128, 56, 1, False), 7),
        ((256, 1024, 40, 1, True), 7),
        ((96, 72, 33, 1, False), -1),
    ],
)
def test_fvm_conv_tile_rule_is_bit_exact(dev, case, want):
    """The shape rule's tile config (`conv_ops.tile_cfg`) gives the same bits as another 32-deep K-tile config."""
    c, k, hw, r, res = case
    if torch.cuda.get_device_properties(dev).multi_processor_count == 36:  # the measured GPU
        assert conv_ops.tile_cfg(hw * hw, k, c, r * r, dev) == want
    g = _gen(c + k)
    x = _half_cl(_randn(g, 1, c, hw, hw), dev)
    wt = _half_cl(_randn(g, k, c, r, r) / math.sqrt(c * r * r), dev)
    b = _randn(g, k).to(dev).half()
    rr = _half_cl(_randn(g, 1, k, hw, hw), dev) if res else None
    pad = [r // 2] * 2
    got = conv_ops.conv_fused(x, wt, b, rr, pad, [1, 1], 1)
    assert torch.equal(got, conv_ops.conv_fused(x, wt, b, rr, pad, [1, 1], 1, cfg=9))


@pytest.mark.parametrize("seed", SEEDS)
def test_fvm_conv_fused_into_slice(dev, seed, record_property):
    """`conv_fused_into` writes a channel slice of a wider buffer and leaves the other channels alone."""
    rng, g, mag = _rng(seed, "conv_into"), _gen(seed), MAGS[seed % 3]
    n, c, k, h, w = (
        rng.choice((1, 2)),
        8 * rng.randint(2, 6),
        8 * rng.randint(1, 6),
        rng.randint(1, 23),
        rng.randint(1, 29),
    )
    x = _half_cl(_randn(g, n, c, h, w, mag=mag), dev)
    wt = _half_cl(_randn(g, k, c, 3, 3) / math.sqrt(9 * c), dev)
    buf = _half_cl(_randn(g, n, k + 16, h, w), dev)
    keep = buf.clone()
    conv_ops.conv_fused_into(x, wt, None, None, [1, 1], [1, 1], 1, buf[:, 8 : 8 + k])
    ref = F.relu(F.conv2d(x.float(), wt.float(), None, 1, 1))
    _cmp(record_property, "fvm conv_fused_into", buf[:, 8 : 8 + k], ref, 2e-2, mag=mag, shape=[n, c, h, w, k])
    torch.testing.assert_close(buf[:, :8], keep[:, :8], rtol=0, atol=0)
    torch.testing.assert_close(buf[:, 8 + k :], keep[:, 8 + k :], rtol=0, atol=0)


def test_fvm_conv_fused_into_stride_contract(dev):
    """1x1 output slices (NCHW-like strides on size-1 dims) are accepted; a batch-strided out view is rejected."""
    g = _gen(0)
    x = _half_cl(_randn(g, 2, 16, 1, 1), dev)
    wt = _half_cl(_randn(g, 24, 16, 3, 3) / 12, dev)
    buf = _half_cl(_randn(g, 2, 40, 1, 1), dev)
    conv_ops.conv_fused_into(x, wt, None, None, [1, 1], [1, 1], 1, buf[:, 8:32])
    ref = F.relu(F.conv2d(x.float(), wt.float(), None, 1, 1))
    torch.testing.assert_close(buf[:, 8:32].float(), ref, rtol=2e-2, atol=2e-2)
    x = _half_cl(_randn(g, 2, 16, 5, 7), dev)
    wide = _half_cl(_randn(g, 4, 24, 5, 7), dev)
    with pytest.raises(ValueError, match="channel slice"):
        conv_ops.conv_fused_into(x, wt, None, None, [1, 1], [1, 1], 1, wide[::2])


@pytest.mark.parametrize("seed", SEEDS)
def test_fvm_pointwise_ops(dev, seed, record_property):
    """dwconv, max / avg pool (ceil mode, count_include_pad), affine_act on a slice, input_nhwc8."""
    rng, g, mag = _rng(seed, "fvm_pw"), _gen(seed), MAGS[seed % 3]
    for _ in range(3):
        n, c, h, w = rng.choice((1, 2)), 8 * rng.randint(1, 9), rng.randint(1, 33), rng.randint(1, 35)
        x = _half_cl(_randn(g, n, c, h, w, mag=mag, offset=rng.choice((0.0, -1.0))), dev)
        r = rng.choice((3, 5, 7)) if min(h, w) >= 3 else 1
        st, pad = rng.choice((1, 2)), r // 2
        wr = _randn(g, r, r, c) / r
        b = _randn(g, c, mag=mag)
        act = rng.randrange(7)
        got = conv_ops.dwconv(x, wr.to(dev).half().contiguous(), b.to(dev).half(), [st, st], [pad, pad], act)
        wq, bq = wr.half().float().permute(2, 0, 1)[:, None].to(dev), b.half().float().to(dev)
        pre = F.conv2d(x.float(), wq, bq, st, pad, groups=c)
        _cmp(
            record_property,
            "fvm dwconv",
            got,
            FVM_ACT[act](pre),
            5e-3,
            pre=pre,
            mag=mag,
            shape=[n, c, h, w, r, st, act],
        )

        kp = rng.choice((2, 3)) if min(h, w) >= 3 else 1
        sp, pp, ceil = rng.choice((1, 2)), rng.randint(0, kp // 2), rng.random() < 0.5
        got = conv_ops.maxpool(x, [kp, kp], [sp, sp], [pp, pp], ceil)
        _cmp(record_property, "fvm maxpool", got, F.max_pool2d(x.float(), kp, sp, pp, 1, ceil), 0.0, mag=mag)
        cip = rng.random() < 0.5
        got = conv_ops.avgpool(x, [kp, kp], [sp, sp], [pp, pp], cip)
        ref = F.avg_pool2d(x.float(), kp, sp, pp, False, cip)  # noqa: FBT003
        _cmp(record_property, "fvm avgpool", got, ref, 2e-3, mag=mag, shape=[n, c, h, w, kp, sp, pp, cip])

        xb = _half_cl(_randn(g, n, c + 8, h, w, mag=mag), dev)
        s, t = _randn(g, c).to(dev), _randn(g, c, mag=mag).to(dev)
        got = conv_ops.affine_act(xb[:, 8:], s, t, act)
        pre = xb[:, 8:].float() * s.view(1, -1, 1, 1) + t.view(1, -1, 1, 1)
        _cmp(record_property, "fvm affine_act", got, FVM_ACT[act](pre), 2e-3, pre=pre, mag=mag)

        ci = rng.randint(1, 8)
        xi = _randn(g, n, ci, h, w, mag=mag).to(dev)
        got = conv_ops.input_nhwc8(xi)
        ref = F.pad(xi.half().float(), (0, 0, 0, 0, 0, 8 - ci))
        _cmp(record_property, "fvm input_nhwc8", got, ref, 0.0, mag=mag)


@pytest.mark.parametrize("seed", SEEDS)
def test_fvm_lin(dev, seed, record_property):
    """Token GEMM `act(x @ w^T + b (+ res))` on the fused 1x1 conv (fp16 accumulate)."""
    rng, g, mag = _rng(seed, "lin"), _gen(seed), MAGS[seed % 3]
    for _ in range(3):
        b_, t, k, nout = rng.choice((1, 2)), rng.randint(1, 300), 8 * rng.randint(1, 64), 8 * rng.randint(1, 48)
        x = _randn(g, b_, t, k, mag=mag).to(dev).half()
        w4 = _half_cl(_randn(g, nout, k, 1, 1) / math.sqrt(k), dev)
        bias = _randn(g, nout, mag=mag).to(dev).half()
        res = _randn(g, b_, t, nout, mag=mag).to(dev).half() if rng.random() < 0.5 else None
        act = rng.choice((0, 1, 5))
        got = conv_ops.lin(x, w4, bias, res, act)
        ref = F.linear(x.float(), w4.float().view(nout, k), bias.float()) + (0 if res is None else res.float())
        _cmp(record_property, "fvm lin", got, FVM_ACT[act](ref), 2e-2, pre=ref, mag=mag, shape=[b_, t, k, nout, act])
        with cublas_gemms():  # every GEMM through cuBLAS (fp32 accumulation): only the fp16 output rounding
            got = conv_ops.lin(x, w4, bias, res, act)
        _cmp(record_property, "lin cublas", got, FVM_ACT[act](ref), 2e-3, pre=ref, mag=mag, shape=[b_, t, k, nout, act])


# --- fastbb ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_fastbb_ln_dwconv(dev, seed, record_property):
    """ln_lastdim (all four vector widths, bias-free), dwconv3_nhwc, dwgate (all three vector widths)."""
    rng, g, mag = _rng(seed, "fastbb_ln"), _gen(seed), MAGS[seed % 3]
    for i in range(4):
        rows, c = rng.randint(1, 700), 8 * rng.choice((rng.randint(1, 4), rng.randint(5, 32), rng.randint(33, 256)))
        x = _randn(g, rows, c, mag=mag, offset=rng.choice((0.0, 3.0))).to(dev).half()
        w, b = _randn(g, c).to(dev), _randn(g, c).to(dev)
        bias_free = i % 2 == 1
        got = fastbb.ln_lastdim(x, w, None if bias_free else b, 1e-5, bias_free=bias_free)
        xf = x.float()
        if bias_free:  # Restormer BiasFree: x * rstd * w (variance around the mean, x not centred)
            ref = xf * torch.rsqrt(xf.var(-1, unbiased=False, keepdim=True) + 1e-5) * w
        else:
            ref = F.layer_norm(xf, (c,), w, b, 1e-5)
        _cmp(record_property, "fastbb ln_lastdim", got, ref, 5e-3, mag=mag, shape=[rows, c, bias_free])

    n, h, w_ = rng.choice((1, 2)), rng.randint(1, 19), rng.randint(1, 23)
    c = 8 * rng.randint(1, 12)
    x = _randn(g, n, h, w_, c, mag=mag).to(dev).half()
    wt, b = (_randn(g, 3, 3, c) / 3).to(dev).half(), _randn(g, c, mag=mag).to(dev).half()
    got = fastbb.dwconv3(x, wt, b)
    ref = F.conv2d(x.float().permute(0, 3, 1, 2), wt.float().permute(2, 0, 1)[:, None], b.float(), 1, 1, groups=c)
    _cmp(record_property, "fastbb dwconv3", got, ref.permute(0, 2, 3, 1), 5e-3, mag=mag, shape=[n, h, w_, c])

    gm = min(mag, 30.0)  # the gate multiplies two convs: 1e3 inputs overflow fp16 (as in PyTorch)
    for hh in (rng.randint(1, 20) * 4, rng.randint(1, 20) * 4 + 2, rng.randint(0, 20) * 2 + 1):  # v4, v2, v1
        x = _randn(g, n, h, w_, 2 * hh, mag=gm).to(dev).half()
        wt, b = (_randn(g, 9, 2 * hh) / 3).to(dev), _randn(g, 2 * hh, mag=gm).to(dev)
        got = fastbb.dwgate(x, wt, b)
        d = F.conv2d(x.float().permute(0, 3, 1, 2), wt.t().reshape(2 * hh, 1, 3, 3), b, 1, 1, groups=2 * hh)
        ref = (F.gelu(d[:, :hh]) * d[:, hh:]).permute(0, 2, 3, 1)
        _cmp(record_property, "fastbb dwgate", got, ref, 5e-3, mag=gm, shape=[n, h, w_, hh])


def _flash(k, qkv: torch.Tensor, rm: int, variant: str) -> torch.Tensor:
    q, kk, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # strided views (token stride 3 * heads * 64)
    b, n, h, d = q.shape
    o = torch.empty(b, n, h, d, device=q.device, dtype=q.dtype)
    fastbb.check_flash64(q, kk, v, o)
    args: list = [q, kk, v, o, n, h]
    for t in (q, kk, v, o):
        args += [t.stride(0), t.stride(1), t.stride(2)]
    log2e = 1.4426950408889634
    k.launch(
        f"flash64_r{rm}_{variant}", ((n + 64 * rm - 1) // (64 * rm), b * h, 1), (128, 1, 1), *args, d**-0.5 * log2e
    )
    return o


@pytest.mark.parametrize("variant", ["hh", "fh", "ff"])
@pytest.mark.parametrize("seed", SEEDS)
def test_fastbb_flash64(dev, seed, variant, record_property):
    """flash64 attention on strided `[B, N, heads, 64]` views of a packed qkv, token counts off the 64 / 128 tiles."""
    rng, g = _rng(seed, f"flash_{variant}"), _gen(seed)
    mag = (1.0, 0.05, 4.0)[seed % 3]  # q k^T logits ~ mag^2 * 8: up to ~130 before the scale (softmax saturates)
    k = fastbb.load(dev)
    for rm in (1, 2):
        b, n, h = rng.choice((1, 2)), rng.choice((1, rng.randint(2, 63), rng.randint(65, 400))), rng.randint(1, 6)
        qkv = _randn(g, b, n, 3, h, 64, mag=mag).to(dev).half()
        got = _flash(k, qkv, rm, variant)
        ref = F.scaled_dot_product_attention(*qkv.float().permute(2, 0, 3, 1, 4)).transpose(1, 2)
        _cmp(record_property, f"fastbb flash64_{variant}", got, ref, 2e-2, mag=mag, shape=[b, n, h, rm])


@pytest.mark.parametrize("variant", ["hh", "fh", "ff"])
@pytest.mark.parametrize("seed", SEEDS)
def test_flash32(dev, seed, variant, record_property):
    """flash32 (head dim 32, gated off) on strided `[B, N, heads, 32]` views of a packed qkv, tokens off the 64 tile."""
    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.kernels import flash32  # noqa: PLC0415 - unpublished library

    try:
        flash32.load(dev)
    except KernelUnavailableError:
        pytest.skip("flash32 binary not built")
    rng, g = _rng(seed, f"flash32_{variant}"), _gen(seed)
    mag = (1.0, 0.05, 6.0)[seed % 3]  # q k^T logits ~ mag^2 * 5.7: up to ~200 before the scale (softmax saturates)
    b, n, h = rng.choice((1, 2)), rng.choice((1, rng.randint(2, 63), rng.randint(65, 400))), rng.randint(1, 9)
    qkv = _randn(g, b, n, 3, h, 32, mag=mag).to(dev).half()
    got = flash32.Flash32(variant, probe=0)(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], 32**-0.5)
    ref = F.scaled_dot_product_attention(*qkv.float().permute(2, 0, 3, 1, 4)).transpose(1, 2)
    _cmp(record_property, f"flash32_{variant}", got, ref, 2e-2, mag=mag, shape=[b, n, h])


@pytest.mark.parametrize("seed", SEEDS)
def test_swin_attn(dev, seed, record_property):
    """swin_attn (gated off) against SDPA with swin_v1.fast's bias + shifted-window mask on views of a packed qkv:
    batch 1-2, window grids from 1 x 1, shift 0, 6 and a random one."""
    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.kernels import swin_attn  # noqa: PLC0415 - unpublished library
    from fastforks.shared.swin_v1.fast import _Geometry  # noqa: PLC0415

    try:
        swin_attn.load(dev)
    except KernelUnavailableError:
        pytest.skip("swin_attn binary not built")
    rng, g = _rng(seed, "swin_attn"), _gen(seed)
    mag = (1.0, 0.05, 6.0)[seed % 3]
    n, d = 144, 32
    for shift in (0, 6, rng.randint(1, 11)):
        b, gh, gw, h = rng.choice((1, 2)), rng.randint(1, 4), rng.randint(1, 5), rng.randint(1, 5)
        nw = gh * gw
        qkv = _randn(g, b, nw * n, 3 * h * d, mag=mag).to(dev).half()
        q, k, v = qkv.view(b, nw, n, 3, h, d).permute(3, 0, 1, 4, 2, 5).unbind(0)
        bias = _randn(g, h, n, n, mag=2.0).to(dev).half()
        mask = _Geometry(gh * 12, gw * 12, 12, shift, dev, torch.float32).mask
        add = bias.float()[None] if mask is None else bias.float()[None] + mask  # [nW or 1, h, N, N]
        qf, kf, vf = (t.float().flatten(0, 1) for t in (q, k, v))
        ref = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=add.repeat(b, 1, 1, 1) if mask is not None else add)
        got = swin_attn.attention(q, k, v, bias, gw, shift)
        _cmp(record_property, "swin_attn", got.flatten(0, 1), ref.transpose(1, 2), 1e-2, mag=mag, shape=[b, gh, gw, h])


@pytest.mark.slow  # transformers import + vit_gemm load: ~3 s on the first seed
@pytest.mark.parametrize("seed", SEEDS)
def test_maskformer_swin_layer(dev, seed, record_property):
    """maskformer's kernels Swin layer (fvm_seg gathers, vit_gemm MLP epilogues, swin_attn on 12 x 12 windows when
    built) against transformers' float32 `SwinLayer`: windows 12 / 7, shift 0 / half, maps off the window grid."""
    import types  # noqa: PLC0415

    from transformers import SwinConfig  # noqa: PLC0415
    from transformers.models.swin.modeling_swin import SwinLayer  # noqa: PLC0415

    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.shared import maskformer  # noqa: PLC0415

    libs = ["vit_gemm", "swin_attn"]
    try:
        from fastforks.kernels import swin_attn  # noqa: PLC0415 - unpublished library

        swin_attn.load(dev)
    except KernelUnavailableError:
        libs.pop()
    rng, g = _rng(seed, "maskformer_swin"), _gen(seed)
    for ws in (12, 7):
        heads, shift = rng.randint(1, 4), rng.choice((0, ws // 2))
        h, w = rng.randint(ws + 1, 5 * ws), rng.randint(ws + 1, 5 * ws)
        layer = SwinLayer(SwinConfig(window_size=ws), heads * 32, (h, w), heads, shift_size=shift).eval()
        with torch.no_grad():
            for prm in layer.parameters():
                prm.copy_(_randn(g, *prm.shape) * (0.5 if prm.dim() > 1 else 0.2) / max(prm.shape[-1], 1) ** 0.5)
            for ln in (layer.layernorm_before, layer.layernorm_after):
                ln.weight.add_(1.0)
            layer.attention.relative_position_bias.relative_position_bias_table.mul_(10.0)
        x = _randn(g, 1, h * w, heads * 32).to(dev)
        with torch.inference_mode():
            ref = layer.to(dev)(x, (h, w))[0]
        wrap = torch.nn.Sequential(layer)
        maskformer._patch_backbone_and_decoder(wrap, kernels=True)
        wrap.half()
        with torch.inference_mode():
            plain = layer(x.half(), (h, w))[0]
            maskformer.MaskFormer.use_kernel_libs(types.SimpleNamespace(model=wrap), libs, dev)
            got = layer(x.half(), (h, w))[0]
        info = {"window": ws, "shift": shift, "shape": [h, w, heads], "libs": libs}
        _cmp(record_property, "maskformer_swin_plain", plain, ref, 1e-2, **info)
        _cmp(record_property, "maskformer_swin_kernels", got, ref, 1e-2, **info)


@pytest.mark.parametrize("seed", SEEDS)
def test_maskformer_group_norm_cl(dev, seed, record_property):
    """maskformer's channels-last GroupNorm (+ the ReLU folded into it, `group_silu` statistics) against float32
    GroupNorm: odd map sizes, 1-2 samples, an offset mean; channels-last output, plain GroupNorm for an NCHW map."""
    from fastforks.shared import maskformer  # noqa: PLC0415

    rng, g = _rng(seed, "maskformer_gn"), _gen(seed)
    mag = MAGS[seed % 3]
    n, c, groups = rng.choice((1, 2)), rng.choice((64, 256)), rng.choice((16, 32))
    h, w = rng.randint(3, 41), rng.randint(3, 41)
    seq = torch.nn.Sequential(torch.nn.GroupNorm(groups, c), torch.nn.ReLU())
    with torch.no_grad():
        seq[0].weight.copy_(_randn(g, c, offset=1.0))
        seq[0].bias.copy_(_randn(g, c))
    seq = seq.to(dev).half()
    x = _randn(g, n, c, h, w, mag=mag, offset=2.0).to(dev).half()
    pre = F.group_norm(x.float(), groups, seq[0].weight.float(), seq[0].bias.float(), seq[0].eps)
    maskformer._group_norms_cl(seq, dev)
    with torch.inference_mode():
        got = seq(x.contiguous(memory_format=CL))
        plain = seq(x)
    assert got.is_contiguous(memory_format=CL)
    info = {"shape": [n, c, h, w], "groups": groups, "mag": mag}
    _cmp(record_property, "maskformer_gn_cl", got, F.relu(pre), 2e-3, pre=pre, **info)
    _cmp(record_property, "maskformer_gn_nchw", plain, F.relu(pre), 2e-3, pre=pre, **info)


@pytest.mark.parametrize("seed", SEEDS)
def test_attn128(dev, seed, record_property):
    """attn128 against SDPA on MultiheadAttention's layout: q [Lq, B, 128], k / v views of a packed
    [Lk, B, 256] projection, lengths off the 64-row tiles (1 key, partial last tiles)."""
    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.kernels import attn128  # noqa: PLC0415

    try:
        attn128.load(dev)
    except KernelUnavailableError:
        pytest.skip("attn128 binary not built")
    rng, g = _rng(seed, "attn128"), _gen(seed)
    mag = (1.0, 0.05, 3.0)[seed % 3]  # q k^T / sqrt(128) logits up to ~mag^2 * 4
    for lq, lk in ((rng.randint(1, 200), 1), (rng.randint(1, 300), rng.randint(2, 400)), (64, 128)):
        b = rng.choice((1, 2))
        q = _randn(g, lq, b, 128, mag=mag).to(dev).half()
        kv = _randn(g, lk, b, 256, mag=mag).to(dev).half()
        q, k, v = q.transpose(0, 1), kv[..., :128].transpose(0, 1), kv[..., 128:].transpose(0, 1)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        _cmp(record_property, "attn128", attn128.attention(q, k, v), ref, 1e-2, mag=mag, shape=[b, lq, lk])


@pytest.mark.parametrize("seed", SEEDS)
def test_frame_attn(dev, seed, record_property):
    """frame_attn (gated off): across-frames attention of a packed [B F P, 3C] projection (F 1..32, head dims 8..64,
    > 8 heads), LayerNorm + per-frame encoding, GEGLU and NHWC GroupNorm against torch in fp32."""
    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.kernels import frame_attn as fa  # noqa: PLC0415 - unpublished library

    try:
        fa.load(dev)
    except KernelUnavailableError:
        pytest.skip("frame_attn binary not built")
    rng, g = _rng(seed, "frame_attn"), _gen(seed)
    mag = (1.0, 0.05, 3.0)[seed % 3]
    for f, heads, d in ((rng.randint(1, 32), 8, rng.choice(fa.HEAD_DIMS)), (32, 12, 8), (rng.randint(2, 31), 3, 64)):
        b, p, c = rng.choice((1, 2)), rng.randint(1, 50), heads * d
        qkv = _randn(g, b * f * p, 3 * c, mag=mag).to(dev).half()
        q, k, v = (t.float().view(b, f, p, heads, d).permute(0, 2, 3, 1, 4) for t in qkv.chunk(3, -1))
        ref = F.scaled_dot_product_attention(q, k, v, scale=d**-0.5).permute(0, 3, 1, 2, 4).reshape(-1, c)
        got = fa.attention(qkv, f, p, heads, d**-0.5)
        _cmp(record_property, "frame_attn attention", got, ref, 1e-2, mag=mag, shape=[b, f, p, heads, d])
    m, c = rng.randint(1, 300), rng.choice((64, 192, 320, 384, 576, 1024))
    x = _randn(g, m, c, mag=mag, offset=0.5).to(dev).half()
    w, bias = (_randn(g, c).to(dev).half() for _ in range(2))
    f, p = rng.randint(1, 32), rng.randint(1, 9)
    pe = _randn(g, f, c).to(dev).half()
    rows = (torch.arange(m, device=dev) // p) % f
    ref = F.layer_norm(x.float(), (c,), w.float(), bias.float(), 1e-5) + pe.float()[rows]
    _cmp(record_property, "frame_attn layer_norm", fa.layer_norm(x, w, bias, 1e-5, pe=pe, positions=p), ref, 2e-3)
    u = _randn(g, m, 2 * c, mag=min(mag, 2.0)).to(dev).half()
    ref = u.float()[:, :c] * F.gelu(u.float()[:, c:])
    _cmp(record_property, "frame_attn geglu", fa.geglu(u), ref, 2e-3)
    n, groups = rng.choice((1, 3, 32)), rng.choice((8, 32))
    c = groups * rng.choice((2, 6, 12))
    x = _randn(g, n, rng.randint(1, 20), rng.randint(1, 30), c, mag=mag, offset=0.5).to(dev).half()
    w, bias = (_randn(g, c).to(dev).half() for _ in range(2))
    ref = F.group_norm(x.float().permute(0, 3, 1, 2), groups, w.float(), bias.float(), 1e-6).permute(0, 2, 3, 1)
    _cmp(record_property, "frame_attn group_norm", fa.group_norm(x, groups, w, bias, 1e-6), ref, 2e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_mask_up(dev, seed):
    """mask_up (gated off): sigmoid(resize(resize(masks, mid)[..., :crop], size)) row blocks (up / down / equal sizes,
    both tile widths) and the sigmoid over every fp16 value: bit-identical to the torch ops."""
    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.kernels import mask_up  # noqa: PLC0415 - unpublished library
    from fastforks.shared.seginfer import resize  # noqa: PLC0415

    try:
        lib = mask_up.load(dev)
    except KernelUnavailableError:
        pytest.skip("mask_up binary not built")
    x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16).to(dev)
    got = torch.empty_like(x)
    lib.launch("sig_test", (256, 1, 1), (256, 1, 1), x, got, x.numel())
    ref = torch.sigmoid(x)
    assert torch.equal(got.isnan(), ref.isnan())
    assert torch.equal(got.nan_to_num(), ref.nan_to_num())
    rng, g = _rng(seed, "mask_up"), _gen(seed)
    cases = [(5, 40, 40, (160, 160), (160, 160), (80, 80))]  # 64-column tiles
    for _ in range(4):
        q, hm, wm = rng.randint(1, 40), rng.randint(3, 50), rng.randint(3, 50)
        mid = (hm * rng.choice((1, 2, 4)), wm * rng.choice((1, 3, 4)))
        crop = (rng.randint(mid[0] // 2, mid[0]), rng.randint(mid[1] // 2, mid[1]))
        down = (rng.randint(-(-crop[0] // 2), 3 * crop[0]), rng.randint(-(-crop[1] // 2), 3 * crop[1]))
        cases.append((q, hm, wm, mid, crop, rng.choice((crop, down))))
    for q, hm, wm, mid, crop, size in cases:
        masks = _randn(g, 1, q, hm, wm, mag=6.0).to(dev).half()
        assert mask_up.supported(masks, mid, crop, size)
        full = torch.sigmoid(resize(F.interpolate(masks, mid, mode="bilinear")[..., : crop[0], : crop[1]], size))
        row0 = rng.randint(0, size[0] - 1)
        out = torch.full((1, q, rng.randint(1, size[0] - row0), size[1]), float("nan"), device=dev, dtype=torch.half)
        mask_up.sigmoid_rows(masks, mid, crop, size, row0, out)
        assert torch.equal(out, full[:, :, row0 : row0 + out.shape[2]]), (q, hm, wm, mid, crop, size, row0)


@pytest.mark.parametrize("seed", SEEDS)
def test_mask_cls(dev, seed):
    """mask_up.classify (gated off): the semantic scores of the activated masks (fp32 sums, rounded once) and their
    argmax (exactly that of the fused scores, NaN largest), any query / class count, odd sizes, a NaN mask."""
    from fastforks._core.errors import KernelUnavailableError  # noqa: PLC0415
    from fastforks.kernels import mask_up  # noqa: PLC0415 - unpublished library
    from fastforks.shared.seginfer import resize  # noqa: PLC0415

    try:
        mask_up.load(dev)
    except KernelUnavailableError:
        pytest.skip("mask_up binary not built")
    rng, g = _rng(seed, "mask_cls"), _gen(seed)
    for i in range(4):
        q, c = rng.randint(1, 70), rng.choice((1, 19, rng.randint(2, 160), 160))
        hm, wm = rng.randint(3, 40), rng.randint(2, 20) * 2  # even mask width (4-byte words)
        mid = (hm * rng.choice((1, 2, 4)), wm * rng.choice((1, 3, 4)))
        crop = (rng.randint(mid[0] // 2, mid[0]), rng.randint(mid[1] // 2, mid[1]))
        size = (rng.randint(-(-crop[0] // 2), 3 * crop[0]), rng.randint(-(-crop[1] // 2), 3 * crop[1]))
        masks = _randn(g, 1, q, hm, wm, mag=6.0).to(dev).half()
        if i == 3:
            masks[0, rng.randrange(q), rng.randrange(hm), rng.randrange(wm)] = float("nan")
        probs = torch.rand((1, q, c), generator=g).to(dev).half()
        assert mask_up.classify_supported(masks, c, mid, crop, size)
        act = torch.sigmoid(resize(F.interpolate(masks, mid, mode="bilinear")[..., : crop[0], : crop[1]], size))
        ref = torch.einsum("bqc,bqhw->bchw", probs.float(), act.float())
        scores = torch.empty((1, c, *size), device=dev, dtype=torch.half)
        labels = torch.full(size, -1, device=dev, dtype=torch.int64)
        mask_up.classify(masks, probs, mid, crop, size, scores)
        mask_up.classify(masks, probs, mid, crop, size, labels)
        torch.testing.assert_close(scores.float(), ref, rtol=1e-3, atol=1e-4, equal_nan=True)
        assert torch.equal(labels, scores[0].argmax(0)), (q, c, hm, wm, mid, crop, size)
    assert not mask_up.classify_supported(masks[..., :-1].contiguous(), 19, mid, crop, size)  # odd mask width


# --- stereo_ops, seg_up, cnn_kernels (igev) -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_stereo_ops(dev, seed, record_property):
    """corr_volume, soft_argmax (top-k), dw_line with random sizes."""
    from fastforks.stereo.models.las2.net.submodule import build_correlation_volume  # noqa: PLC0415

    rng, g, mag = _rng(seed, "stereo_ops"), _gen(seed), MAGS[seed % 3]
    so = las2_kernels.stereo_ops
    k = so.load(dev)
    n, c, h, w = rng.choice((1, 2)), rng.randint(1, 80), rng.randint(1, 9), rng.randint(1, 90)
    d = rng.randint(1, 70)
    fl, fr = (_half_cl(_randn(g, n, c, h, w, mag=math.sqrt(mag)), dev) for _ in range(2))
    got = las2_kernels.corr_volume(k, fl, fr, d)
    _cmp(record_property, "stereo_ops corr_volume", got, build_correlation_volume(fl.float(), fr.float(), d), 2e-3)

    topk = rng.choice((0, 0, 2, 3))
    cost = _randn(g, n, 2 * d, h, w, mag=min(mag, 8.0)).to(dev).half()[:, ::2]  # a strided view
    got = so.soft_argmax(k, cost, topk)
    if topk:  # ties: the kernel takes the lower d first, torch.topk any; checked for range only
        assert ((got >= 0) & (got <= d - 1)).all()
    else:
        disp = torch.arange(d, device=dev, dtype=torch.float32).view(1, d, 1, 1)
        ref = (F.softmax(cost.float(), 1) * disp).sum(1, keepdim=True)
        _cmp(record_property, "stereo_ops soft_argmax", got, ref, 1e-4, mag=mag, shape=[n, d, h, w])

    kk, axis = 2 * rng.randint(0, 10) + 1, rng.randint(0, 1)
    x = _half_cl(_randn(g, n, c, h, w, mag=mag), dev)
    res = _half_cl(_randn(g, n, c, h, w, mag=mag), dev)
    wt, b = _randn(g, c, kk).to(dev) / math.sqrt(kk), _randn(g, c, mag=mag).to(dev)
    shape = (c, 1, 1, kk) if axis == 0 else (c, 1, kk, 1)
    pad = (0, kk // 2) if axis == 0 else (kk // 2, 0)
    ref = F.conv2d(x.float(), wt.view(shape), b, padding=pad, groups=c) + res.float()
    got = so.dw_line(k, x, wt.t().contiguous(), b, axis, res=res)
    _cmp(record_property, "stereo_ops dw_line", got, ref, 5e-3, mag=mag, shape=[n, c, h, w, kk, axis])


@pytest.mark.parametrize("seed", SEEDS)
def test_seg_up_add(dev, seed, record_property):
    """`up_add`: base + bilinear resize of z (one or two steps), 2 or 8 channels per thread, relu."""
    rng, g, mag = _rng(seed, "seg_up"), _gen(seed), MAGS[seed % 3]
    for _ in range(4):
        b, c = rng.choice((1, 2)), 2 * rng.randint(1, 40)
        h, w = rng.randint(1, 17), rng.randint(1, 19)
        mid = (h * rng.randint(1, 3), w * rng.randint(1, 3))
        hh, ww = mid if rng.random() < 0.4 else (mid[0] * 2 + rng.randint(0, 3), mid[1] * 2 + rng.randint(0, 3))
        z = _randn(g, b, h, w, c, mag=mag).to(dev).half()
        base = _randn(g, b, hh, ww, c, mag=mag).to(dev).half()
        out = torch.empty_like(base)
        relu = rng.random() < 0.5
        seg_up.up_add(z, base, out, mid, relu=relu)
        zc = z.float().permute(0, 3, 1, 2)
        up = F.interpolate(zc, size=mid, mode="bilinear", align_corners=False)
        if tuple(mid) != (hh, ww):
            up = F.interpolate(up, size=(hh, ww), mode="bilinear", align_corners=False)  # composed in fp32
        ref = base.float() + up.permute(0, 2, 3, 1)
        _cmp(
            record_property,
            "seg_up up_add",
            out,
            F.relu(ref) if relu else ref,
            5e-3,
            mag=mag,
            shape=[b, c, h, w, *mid, hh, ww],
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_cnn_epilogue_instance_norm(dev, seed, record_property):
    """`epilogue` (8-channel and scalar kernels, residual, extended activations) and `instance_norm` (batch 1 and 2)."""
    rng, g, mag = _rng(seed, "cnn_epi"), _gen(seed), MAGS[seed % 3]
    cnn_kernels.load(dev)
    for _ in range(3):
        n, c, h, w = (
            rng.choice((1, 2)),
            rng.choice((rng.randint(1, 7), 8 * rng.randint(1, 16))),
            rng.randint(1, 31),
            rng.randint(1, 33),
        )
        act = rng.choice(list(CNN_ACT))
        y = _half_cl(_randn(g, n, c, h, w, mag=mag), dev)
        s, t = _randn(g, c).to(dev), _randn(g, c, mag=mag).to(dev)
        r = _half_cl(_randn(g, n, c, h, w, mag=mag), dev) if rng.random() < 0.5 else None
        ref = y.float() * s.view(1, -1, 1, 1) + t.view(1, -1, 1, 1) + (0 if r is None else r.float())
        got = cnn_kernels.epilogue(y, s, t, cnn_kernels.ACT[act], r)
        _cmp(record_property, "igev epilogue", got, CNN_ACT[act](ref), 2e-3, pre=ref, mag=mag, shape=[n, c, h, w, act])

        if h * w > 1:
            x = _half_cl(_randn(g, n, c, h, w, mag=mag, offset=rng.choice((0.0, 2.0))), dev)
            ref = F.instance_norm(x.float(), eps=1e-5).relu()
            got = cnn_kernels.instance_norm(x, 1e-5, cnn_kernels.ACT["relu"])
            _cmp(record_property, "igev instance_norm", got, ref, 5e-3, mag=mag, shape=[n, c, h, w])


def test_cnn_instance_stats_large_maps(dev):
    """`instance_stats` / `instance_norm` on maps above one stats block per sample, with a mean far above the spread
    (the kernel's shifted sums): mean, variance and the normalized map vs fp32 PyTorch, 4-D and 5-D, batch 1 and 2."""
    g = _gen(0)
    cnn_kernels.load(dev)
    for n, c, sp in ((1, 48, (203, 301)), (2, 64, (157, 211)), (1, 8, (6, 50, 70)), (2, 2048, (9, 11))):
        x = (
            (_randn(g, n, c, *sp) * 0.1 + 50)
            .to(dev)
            .half()
            .contiguous(memory_format=cnn_kernels.memory_format(2 + len(sp)))
        )
        dims = tuple(range(2, x.dim()))
        var, mean = torch.var_mean(x.float(), dims, unbiased=False, keepdim=True)
        m_got, v_got = cnn_kernels.instance_stats(x)
        torch.testing.assert_close(m_got.float(), mean, rtol=0, atol=1e-5 * 50)
        torch.testing.assert_close(v_got.float(), var, rtol=2e-3, atol=1e-6)
        ref = (x.float() - mean) * torch.rsqrt(var + 1e-5)
        _cmp(
            lambda *_: None,
            "igev instance_norm big",
            cnn_kernels.instance_norm(x, 1e-5, cnn_kernels.ACT["none"]),
            ref,
            5e-3,
        )


def test_timm_blocks_on_dpt_fused(dev):
    """`use_flash_attention(fused=...)`: timm ViT blocks on `dpt_fused` GEMMs (fp16) vs the fp32 blocks; the input
    tokens stay unchanged (the iterative ViTs keep them)."""
    from fastforks.kernels import dpt_fused  # noqa: PLC0415
    from fastforks.shared.timm_blocks import Block, create_vit_blocks  # noqa: PLC0415
    from fastforks.shared.timm_blocks.flash import use_flash_attention  # noqa: PLC0415

    torch.manual_seed(0)
    vit = create_vit_blocks("vit_small_patch16_224").to(dev).eval()
    x = torch.randn(2, 333, 384, device=dev)
    with torch.inference_mode():
        blocks = [b for b in vit.modules() if isinstance(b, Block)][:3]
        ref = x
        for b in blocks:
            ref = b(ref)
        for b in blocks:
            b.half()
        assert use_flash_attention(torch.nn.Sequential(*blocks), fused=dpt_fused.load(dev)) == 3
        y = xh = x.half()
        keep = xh.clone()
        for b in blocks:
            y = b(y)
        assert torch.equal(xh, keep)
    _cmp(lambda *_: None, "timm block dpt_fused", y, ref, 2e-2)


@pytest.mark.parametrize("seed", SEEDS)
def test_vol_norm(dev, seed, record_property):
    """`vol_norm.norm_act_` (channels-last 3D, batch 1 and 2) = `leaky_relu(instance_norm(x, w, b))` in fp32."""
    rng, g, mag = _rng(seed, "vol_norm"), _gen(seed), MAGS[seed % 3]
    vol_norm.load(dev)
    for _ in range(3):
        n, c = rng.choice((1, 2)), 8 * rng.randint(1, 40)
        d, h, w = rng.randint(1, 19), rng.randint(2, 23), rng.randint(1, 37)
        x = _randn(g, n, c, d, h, w, mag=mag, offset=rng.choice((0.0, 2.0)))
        x = x.to(dev).half().contiguous(memory_format=torch.channels_last_3d)
        wt, b = (_randn(g, c) * 0.5 + 1).to(dev).half(), (_randn(g, c) * 0.3).to(dev).half()
        ref = F.leaky_relu(F.instance_norm(x.float(), weight=wt.float(), bias=b.float(), eps=1e-5), 0.01)
        assert vol_norm.supported(x)
        # Offset a contiguous bias to exercise unaligned vector reads as well as odd spatial sizes.
        conv_bias = _randn(g, c + 1).to(dev).half()[1:]
        slope = rng.choice((0.0, 0.01, 1.0))
        explicit = vol_norm.norm_act_(x + conv_bias.view(1, -1, 1, 1, 1), wt, b, 1e-5, slope)
        fused = vol_norm.norm_act_(x.clone(), wt, b, 1e-5, slope, conv_bias=conv_bias)
        assert torch.equal(fused, explicit)
        got = vol_norm.norm_act_(x, wt, b, 1e-5, 0.01)
        _cmp(record_property, "vol_norm", got, ref, 5e-3, shape=[n, c, d, h, w])


def test_volume_padded_rotary_rounding(dev):
    """The fused ViT kernel writes both rotary channels and zero padding with the eager FP16 rounding."""
    g = _gen(497)
    x = _randn(g, 2, 257, 3, 66).to(device=dev, dtype=torch.float16).transpose(1, 2)
    sin, cos = (_randn(g, 257, 66).to(dev) for _ in range(2))
    rot = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).reshape(x.shape)
    expected = F.pad((x * cos + rot * sin).half(), (0, 6))
    got = vol_norm.rotary_padded66(x, sin, cos)
    assert got.is_contiguous()
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("seed", SEEDS)
def test_restoration_row_layer_norm(dev, seed, record_property):
    """Four- and eight-element vectors agree with an FP32 tokenwise normalization rounded to FP16."""
    rng, generator, mag = _rng(seed, "sr_norm"), _gen(seed), MAGS[seed % 3]
    for channels in (60, 144, 180, 240, 308, 536, 1020, 2048):
        rows = rng.randint(1, 511)
        x = _randn(generator, rows, channels, mag=mag).to(dev).half()
        w, b = (_randn(generator, channels).to(dev) for _ in range(2))
        expected = F.layer_norm(x.float(), (channels,), w, b, 1e-5)
        got = sr_norm.layer_norm(x, w, b, 1e-5)
        _cmp(record_property, "restoration row LayerNorm", got, expected, 5e-3, mag=mag, shape=[rows, channels])


@pytest.mark.parametrize("channels", [180, 240])
def test_restoration_layer_norm_fp16_rounding(dev, channels):
    """Low-variance, shifted rows keep the exact CUDA PyTorch FP16 result."""
    rows = 821
    generator = _gen(8390)
    x = (_randn(generator, rows * channels + 4) * 0.003 - 7).to(dev).half()[4:].view(rows, channels)
    w, b = (_randn(generator, channels).to(dev).half() for _ in range(2))
    eps = 1e-5 / 64**2
    expected = F.layer_norm(x, (channels,), w, b, eps)
    actual = sr_norm.layer_norm_ordered(x, w, b, eps)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


# --- NF4 dequantization (nf4) ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_nf4_dequant(dev, seed):
    """`nf4.dequant` on random bytes and scales = the portable decode `(code[nibble] * absmax).to(bf16)`, bit-exact."""
    rng, g = _rng(seed, "nf4"), _gen(seed)
    nf4.load(dev)
    code = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0], device=dev)
    code = torch.cat([code, torch.tensor([0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0], device=dev)])
    for _ in range(3):
        n = 32 * rng.randint(1, 4096)  # bytes: 64 weights = 32 bytes per absmax
        q = torch.randint(0, 256, (n,), generator=g, dtype=torch.int32).to(torch.uint8).to(dev)
        absmax = (torch.rand(n // 32, generator=g) * MAGS[seed % 3]).to(dev).bfloat16()
        idx = torch.stack([q >> 4, q & 15], dim=1).reshape(-1).long()
        ref = (code[idx].view(-1, 64) * absmax.float()[:, None]).to(torch.bfloat16).reshape(-1)
        got = nf4.dequant(q, absmax, code, torch.empty(2 * n, dtype=torch.bfloat16, device=dev))
        assert torch.equal(got, ref), n


@pytest.mark.parametrize("seed", SEEDS)
def test_nf4_epilogues(dev, seed):
    """The fused LoRA / modulation / RMS-RoPE epilogues = their PyTorch chains (Marigold V2 `NF4Linear`), bit-exact."""
    rng, g, mag = _rng(seed, "nf4epi"), _gen(seed), MAGS[seed % 3]
    nf4.load(dev)
    bf = torch.bfloat16
    t, n = rng.randint(1, 300), 8 * rng.randint(1, 64)
    y, lo = (_randn(g, 1, t, n, mag=mag).to(dev).to(bf) for _ in range(2))
    gate, scale, shift = (_randn(g, n).to(dev).to(bf) for _ in range(3))
    res, x = (_randn(g, 1, t, n, mag=mag).to(dev) for _ in range(2))
    s = y.float() + lo
    assert torch.equal(nf4.lora_f32(y, lo), s)
    assert torch.equal(nf4.lora_bf16(y, lo), s.to(bf))
    assert torch.equal(nf4.lora_gelu_bf16(y, lo), F.gelu(s, approximate="tanh").to(bf))
    assert torch.equal(nf4.lora_gate_res(y, lo, gate, res.clone()), res + s * gate)
    assert torch.equal(nf4.mod_bf16(x, scale, shift), (x * scale + shift).to(bf))
    heads, d, t2 = rng.randint(1, 4), 2 * rng.randint(1, 64), rng.randint(1, 50)
    xa, xb = _randn(g, 1, t2, heads, d, mag=mag).to(dev), _randn(g, 1, t, heads, d, mag=mag).to(dev)
    wa, wb = torch.rand(d, generator=g).to(dev), torch.rand(d, generator=g).to(dev)
    f = torch.polar(torch.ones(t2 + t, 1, d // 2), torch.rand(t2 + t, 1, d // 2, generator=g) * 100).to(dev)

    def rms(v, w):
        return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * w

    xc = torch.view_as_complex(torch.cat([rms(xa, wa), rms(xb, wb)], 1).reshape(1, t2 + t, heads, -1, 2))
    ref = torch.view_as_real(xc * f).flatten(3).to(bf)
    out = torch.empty(1, t2 + t, heads, d, dtype=bf, device=dev)
    nf4.rms_rope_bf16(xa, wa, f, out, 0)
    assert torch.equal(nf4.rms_rope_bf16(xb, wb, f, out, t2), ref)


@pytest.mark.parametrize("tokens", [1, 77, 513, 6000])
@pytest.mark.parametrize("with_lora", [False, True])
def test_nf4_fused_projection_rope(dev, tokens, with_lora):
    from fastforks.kernels import nf4  # noqa: PLC0415 - CUDA kernel only

    g = torch.Generator(device=dev).manual_seed(131)
    offset, heads, width = 77, 24, 128
    shape = (1, tokens, heads, width)
    base = torch.randn(shape, dtype=torch.bfloat16, device=dev, generator=g)
    lora = torch.randn(shape, dtype=torch.bfloat16, device=dev, generator=g).mul_(0.125) if with_lora else None
    w = torch.rand(width, device=dev, generator=g).add_(0.5)
    angle = torch.rand(tokens + offset, 1, width // 2, device=dev, generator=g).mul_(10)
    f = torch.polar(torch.ones_like(angle), angle)
    expected = torch.zeros((1, tokens + offset, heads, width), dtype=torch.bfloat16, device=dev)
    actual = torch.zeros_like(expected)
    nf4.rms_rope_bf16(base.float() if lora is None else nf4.lora_f32(base, lora), w, f, expected, offset)
    nf4.lora_rms_rope128(base.flatten(2), None if lora is None else lora.flatten(2), w, f, actual, offset=offset)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# --- cuDNN fp16-accumulate convs (cudnn_hacc) ------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_cudnn_hacc_conv(dev, seed, record_property):
    """Random 2-D / 3-D conv geometries on the fp16-accumulate cuDNN plans against an fp32 conv."""
    rng, g, mag = _rng(seed, "hacc"), _gen(seed), MAGS[seed % 3]
    cudnn_hacc.load(dev)
    conv = cudnn_hacc.CudnnHalfConv()
    for i in range(4):
        three_d = i == 3
        n, c, k = rng.choice((1, 2)), 8 * rng.randint(1, 12), 8 * rng.randint(1, 12)
        r = rng.choice((1, 3)) if three_d else rng.choice((1, 3, 5))
        st, pad = rng.choice((1, 2)), r // 2
        sp = [rng.randint(r, 13) for _ in range(3 if three_d else 2)]
        mf = torch.channels_last_3d if three_d else CL
        x = _randn(g, n, c, *sp, mag=mag).to(dev).half().contiguous(memory_format=mf)
        wt = (_randn(g, k, c, *[r] * len(sp)) / math.sqrt(c * r ** len(sp))).to(dev).half().contiguous(memory_format=mf)
        b = _randn(g, k, mag=mag).to(dev).half()
        got = conv.conv(x, wt, b, [pad] * len(sp), [st] * len(sp))
        fn = F.conv3d if three_d else F.conv2d
        ref = fn(x.float(), wt.float(), b.float(), st, pad)
        _cmp(record_property, "cudnn_hacc conv", got, ref, 2e-2, mag=mag, shape=[n, c, *sp, k, r, st])


# --- RAFT (raft_flow): the lookup without a correlation volume, the coordinate grid, both upsamplings ----------------
# The other raft_flow kernels (InstanceNorm, conv epilogues, the GRU gates, the flow convs, SEA-RAFT's depthwise conv)
# take the engines' packed weights; tests/test_flow_raft.py and tests/test_flow_sea_raft.py check them through the
# engines against the portable fp32 runners.


@pytest.mark.parametrize("large", [True, False])
@pytest.mark.parametrize("seed", SEEDS)
def test_raft_flow(dev, seed, large, record_property):
    """avgpool2 + corr_lookup against the all-pairs pyramid of `raft/net.py`, init_coords, convex and bilinear 8x."""
    from fastforks._core.kernels import linear  # noqa: PLC0415
    from fastforks.flow._raft import coords_grid  # noqa: PLC0415
    from fastforks.flow.models.raft import net  # noqa: PLC0415
    from fastforks.kernels import raft_flow  # noqa: PLC0415

    rng, g, mag = _rng(seed, f"raft_flow{large}"), _gen(seed), MAGS[seed % 3]
    k = raft_flow.load(dev)
    c, radius = (256, 4) if large else (128, 3)
    h, w = rng.randint(16, 40), rng.randint(16, 40)  # 16: the engines' smallest grid (2 x 2 cells at level 3)
    p = h * w
    f1, f2 = (_randn(g, h, w, c, mag=math.sqrt(mag)).to(dev).half() for _ in range(2))
    pyr = [f2]
    for _ in range(3):
        src = pyr[-1]
        hd, wd = src.shape[0] // 2, src.shape[1] // 2
        dst = torch.empty(hd, wd, c, device=dev, dtype=torch.half)
        k.launch("avgpool2", *linear(hd * wd * c // 8), src, src.shape[0], src.shape[1], dst, hd, wd, c)
        pyr.append(dst)

    coords = torch.full((p, 2), float("nan"), device=dev)
    k.launch("init_coords", *linear(p), coords, w, p)
    grid = coords_grid(1, h, w, dev)

    def nchw(t: torch.Tensor) -> torch.Tensor:  # the kernels' [h * w, C] -> [1, C, h, w]
        return t.view(h, w, -1).permute(2, 0, 1)[None]

    assert torch.equal(nchw(coords), grid)
    move = rng.choice((0.7, 5.0, 40.0))  # sub-cell, inside the window of the fine levels, over the border
    coords += _randn(g, p, 2, mag=move).to(dev)

    n = 4 * (2 * radius + 1) ** 2
    stride = (n + 7) // 8 * 8 + 8 * rng.randint(0, 1)
    look = torch.full((h, w, stride), float("nan"), device=dev, dtype=torch.half)
    name = "corr_tile_c256_r4" if large else "corr_lookup_c128_r3"  # what the engines launch
    raft_flow.corr_lookup(k, name, f1, pyr, h, w, coords, look, stride, 1.0 / math.sqrt(c))
    f1n, f2n = (t.permute(2, 0, 1)[None].float() for t in (f1, f2))
    ref = net._lookup(net._pyramid(f1n, f2n, 4), nchw(coords), radius)
    info = {"mag": mag, "shape": [h, w, c], "move": move}
    _cmp(record_property, f"raft_flow {name}", look[..., :n].permute(2, 0, 1)[None], ref, 6.4e-4, **info)
    assert not look[..., n:].any()  # the channels up to the stride are zero padding

    flow, hh, ww = nchw(coords) - grid, 8 * h, 8 * w
    out = torch.full((2, hh, ww), float("nan"), device=dev)
    k.launch("upsample_bilinear", *linear(hh * ww), coords, h, w, out)
    _cmp(record_property, "raft_flow upsample_bilinear", out[None], net._upsample(flow, None), 1e-6, **info)
    mask = _randn(g, p, 576, mag=min(mag, 30.0)).to(dev).half()  # the raw conv output, before the 0.25
    out = torch.full((2, hh, ww), float("nan"), device=dev)
    k.launch("upsample_convex", *linear(hh * ww), coords, mask, h, w, out)
    _cmp(
        record_property,
        "raft_flow upsample_convex",
        out[None],
        net._upsample(flow, 0.25 * nchw(mask).float()),
        4.7e-7,
        **info,
    )


@pytest.mark.parametrize("move", ["smooth", "random", "border"])
@pytest.mark.parametrize("c", [256, 1024])
def test_raft_flow_corr_tile_matches_warp(dev, c, move):
    """`corr_tile` (tensor-core tiles, per-level warp fallback) equals the warp-per-pixel `corr_lookup` up to fp32
    summation order: smooth flow (the GEMM path), random windows (the fallback), windows over the border; sizes off
    the 8 x 4 tile, output stride with zero padding."""
    from fastforks.kernels import raft_flow  # noqa: PLC0415

    g = torch.Generator(device=dev).manual_seed(c + len(move))
    h, w = 29, 43
    f1 = torch.randn(h, w, c, device=dev, generator=g).half()
    x = torch.randn(1, c, h, w, device=dev, generator=g).half()
    pyr = [x[0].permute(1, 2, 0).contiguous()]
    for _ in range(3):
        x = F.avg_pool2d(x, 2)
        pyr.append(x[0].permute(1, 2, 0).contiguous())
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    if move == "smooth":
        xy = torch.stack((xx + 3 * torch.sin(yy / 5.0) + 0.3, yy + 0.1 * xx - 1.7), -1)
    elif move == "random":
        xy = torch.rand(h, w, 2, device=dev, generator=g) * torch.tensor([w, h], device=dev)
    else:
        xy = torch.stack((xx + 0.9 * w, yy - 0.7 * h), -1).float()
    xy = xy.float().contiguous()
    stride = 4 * 81 + 4
    got, want = (torch.full((h, w, stride), float("nan"), device=dev, dtype=torch.half) for _ in range(2))
    k, scale = raft_flow.load(dev), 1 / math.sqrt(c)
    raft_flow.corr_lookup(k, f"corr_tile_c{c}_r4", f1, pyr, h, w, xy, got, stride, scale)
    raft_flow.corr_lookup(k, f"corr_lookup_c{c}_r4", f1, pyr, h, w, xy, want, stride, scale)
    assert not got[..., 4 * 81 :].any()
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)  # one fp16 rounding step of |corr| < 8


@pytest.mark.gpu
def test_vol_norm_repeatable() -> None:
    """A repeated reduction must not move voxel logits across a decision boundary."""
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(710)
    x = torch.randn(2, 32, 32, 64, 64, device=device, dtype=torch.float16, generator=rng)
    x = x.contiguous(memory_format=torch.channels_last_3d)
    scale = torch.randn(32, device=device, dtype=x.dtype, generator=rng)
    bias = torch.randn_like(scale)
    expected = vol_norm.norm_act_(x.clone(), scale, bias, 1e-5, 0.01)
    for _ in range(3):
        assert torch.equal(vol_norm.norm_act_(x.clone(), scale, bias, 1e-5, 0.01), expected)


@pytest.mark.parametrize(("height", "width", "channels"), [(2, 3, 6), (11, 17, 96), (249, 372, 96)])
def test_stereo_fused_feature_flaw(dev, height, width, channels):
    from fastforks.kernels.stereo_warp import flaw_into  # noqa: PLC0415 - CUDA kernel only
    from fastforks.stereo.models.monster.net.inference import warp  # noqa: PLC0415 - reference warp

    g = torch.Generator(device=dev).manual_seed(28)

    def features() -> torch.Tensor:
        return torch.randn(1, height, width, channels, device=dev, dtype=torch.float16, generator=g).permute(0, 3, 1, 2)

    right, left = features(), features()
    disp = torch.randn(1, 1, height, width * 2, device=dev, generator=g)[..., ::2].mul_(width / 3)
    disp[..., 0, 0] = -2 * width
    disp[..., -1, -1] = 2 * width
    out = torch.ones(1, height, width, channels + 8, device=dev, dtype=torch.float16).permute(0, 3, 1, 2)
    flaw_into(right, left, disp, out[:, 2 : 2 + channels])
    expected = (warp(right.float(), disp) - left.float()).half()
    torch.testing.assert_close(out[:, 2 : 2 + channels], expected, atol=0, rtol=0)
    assert torch.all(out[:, :2] == 1)
    assert torch.all(out[:, 2 + channels :] == 1)


@pytest.mark.parametrize(("rows", "columns"), [(5, 37), (11, 4097)])
def test_gmflow_two_channel_expectation(dev, rows, columns):
    from fastforks.kernels.gmflow import load  # noqa: PLC0415 - CUDA kernel only

    generator = torch.Generator(device=dev).manual_seed(65)
    scores = torch.randn(2, rows, columns, device=dev, generator=generator, dtype=torch.float32)
    values = torch.randn(2, columns, 2, device=dev, generator=generator, dtype=torch.float32)
    out = torch.full((2, rows + 4, 2), -1000.0, dtype=torch.float32, device=dev)
    load(scores.device).launch(
        "expectation2", (rows, 2, 1), (256, 1, 1), scores, values, out[:, 2:], rows, columns, rows + 4
    )
    torch.testing.assert_close(out[:, 2:-2], torch.bmm(scores.softmax(-1), values), rtol=2e-5, atol=2e-6)
    assert torch.all(out[:, :2] == -1000)
    assert torch.all(out[:, -2:] == -1000)


@pytest.mark.parametrize(("tokens", "width"), [(11, 64), (17, 1024)])
def test_vggt_omega_join_layer_norm(dev, tokens, width):
    from fastforks.kernels.vggt_omega import load  # noqa: PLC0415 - CUDA kernel only

    generator = torch.Generator(device=dev).manual_seed(29)
    left = torch.randn(3, tokens + 3, width, generator=generator, device=dev)[:, 1 : tokens + 1]
    right = torch.randn(3, tokens + 5, width, generator=generator, device=dev)[:, 3 : tokens + 3]
    weight = torch.randn(2 * width, generator=generator, device=dev)
    bias = torch.randn(2 * width, generator=generator, device=dev)
    out = left.new_empty((3, tokens, 2 * width), dtype=torch.float16)
    expected = F.layer_norm(torch.cat((left, right), -1), (2 * width,), weight, bias, 1e-6).half()
    load(left.device).launch(
        "omega_join_ln",
        (3 * tokens, 1, 1),
        (256, 1, 1),
        left,
        right,
        out,
        weight,
        bias,
        tokens,
        *left.stride()[:2],
        *right.stride()[:2],
        width,
        1e-6,
    )
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=5e-4)


@pytest.mark.parametrize(("shape", "size"), [((2, 7, 11, 32), (17, 37)), ((2, 1, 5, 8), (1, 13))])
def test_dpt_resize_rows(dev, shape, size):
    from fastforks.kernels import dpt_fused, dpt_resize  # noqa: PLC0415 - CUDA kernels only

    generator = torch.Generator(device=dev).manual_seed(81)
    image = torch.randn(shape, dtype=torch.float16, generator=generator, device=dev)
    full = dpt_fused.load(dev).bilinear(image, size, align_corners=True)
    for start in range(0, size[0], 5):
        stop = min(start + 5, size[0])
        stripe = dpt_resize.rows(image, size, (start, stop))
        torch.testing.assert_close(stripe, full[:, start:stop], rtol=0, atol=0)


@pytest.mark.parametrize("seed", SEEDS)
def test_conv_dilated(dev, seed):
    """cnn_kernels.conv_ep of a dilated conv on seg_conv (`prepare_generic(dilated=True)`) matches the fp32 conv with
    the affine + ReLU / residual epilogue within the fp16-accumulation bound: 8-128 channels, 3x3 / 5x5 / 3x5 kernels,
    unequal dilation, padding and stride; a misaligned input takes the cuDNN fallback."""
    r, g = _rng(seed, "conv_dilated"), _gen(seed)
    for _ in range(6):
        c, k, n = 8 * r.randint(1, 16), 8 * r.randint(1, 16), r.choice((1, 2))
        ks = r.choice(((3, 3), (5, 5), (3, 5)))
        dil = (r.randint(2, 6), r.randint(1, 6))
        pad = tuple(r.randint(0, d * (q // 2)) for d, q in zip(dil, ks, strict=True))
        stride = (r.choice((1, 2)), r.choice((1, 2)))
        conv = torch.nn.Conv2d(c, k, ks, stride, pad, dil, bias=r.random() < 0.5)
        model = torch.nn.Sequential(conv).to(dev).eval()
        cnn_kernels.prepare_generic(model, dev, dilated=True)
        assert conv._seg
        h, w = r.randint(max(ks) * max(dil), 90), r.randint(max(ks) * max(dil), 90)
        x = _randn(g, n, c, h, w).to(dev, torch.float16).contiguous(memory_format=CL)
        s, t = (torch.rand(k, generator=g) + 0.5).to(dev), _randn(g, k).to(dev)
        ref = F.conv2d(x.float(), conv.weight.float(), None, stride, pad, dil)
        ref = ref * s.view(1, -1, 1, 1) + t.view(1, -1, 1, 1)
        res = _randn(g, *ref.shape).to(dev, torch.float16).contiguous(memory_format=CL)
        flat = torch.empty(x.numel() + 1, device=dev, dtype=torch.float16)
        moved = flat[1:].view(n, h, w, c).permute(0, 3, 1, 2).copy_(x)  # 2-byte aligned: the cuDNN fallback
        tol = 2e-2 * (1 + ref.abs()) + 5e-4 * (c * ks[0] * ks[1]) ** 0.5
        cases = ((x, 1, None, ref.relu()), (x, 0, res, ref + res.float()), (moved, 1, None, ref.relu()))
        for a, act, rr, want in cases:
            if a is x and n == 1:
                assert cnn_kernels.conv_dilated(conv, a, s, t, act, rr) is not None
            got = cnn_kernels.conv_ep(conv, a, s, t, act, r=rr)
            assert got.shape == want.shape
            assert bool(((got.float() - want).abs() <= tol).all()), (n, c, k, ks, dil, pad, stride, h, w, act)


def test_torch_resize_table_stream_and_capture(dev):
    table = torch_resize._table
    cache = torch_resize._stream_table
    cache.cache_clear()
    a, b = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
    with torch.cuda.stream(a):
        weights, _, _ = table(931, 257, torch.float32, dev)
    with torch.cuda.stream(b):
        other, _, _ = table(931, 257, torch.float32, dev)
    torch.cuda.synchronize(dev)
    assert weights.data_ptr() != other.data_ptr()
    assert torch.equal(weights, other)
    graph = torch.cuda.CUDAGraph()
    before = cache.cache_info()
    with torch.cuda.graph(graph, stream=b):
        recorded, _, _ = table(931, 257, torch.float32, dev)
        result = recorded.clone()
    assert cache.cache_info() == before
    for width in range(500, 500 + torch_resize._TABLE_CACHE_SIZE + 1):
        table(width, 257, torch.float32, dev)
    assert cache.cache_info().currsize == torch_resize._TABLE_CACHE_SIZE
    graph.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(result, weights)


@pytest.mark.parametrize("seed", SEEDS)
def test_soma_fit(dev, seed):
    """soma_fit's rotations equal gem-x-body's PyTorch fit (float64 SVD): 1-pair joints, padded rows, batch 1-3."""
    from fastforks.pose.models.gemx.cuda import _best_rotation  # noqa: PLC0415 - only this test needs the model code

    r, g = _rng(seed, "soma_fit"), _gen(seed)
    for width in (1, r.randint(4, 40), r.randint(300, 900)):
        batch, joints, verts = r.randint(1, 3), r.randint(2, 40), 1000
        count = torch.randint(min(3, width), width + 1, (joints,), generator=g)
        real = (torch.arange(width) < count[:, None])[..., None]
        near = torch.randint(verts, (joints, width), generator=g)
        mesh, centre = _randn(g, batch, verts, 3), _randn(g, batch, joints, 3)
        pairs = (mesh[:, near] - centre[:, :, None]).double() * real
        turn = torch.linalg.qr(_randn(g, joints, 3, 3).double())[0]
        turn *= torch.linalg.det(turn).sign()[:, None, None]
        origin = (pairs[0] @ turn + 0.05 * _randn(g, joints, width, 3).double()) * real
        flat, repeated = pairs.flatten(0, 1).to(dev), origin.repeat(batch, 1, 1).to(dev)
        want = _best_rotation(flat, repeated, count.repeat(batch).to(dev))
        got = soma_fit.first(mesh.to(dev), centre.to(dev), near.to(dev), origin.to(dev), count.to(dev))
        assert got is not None
        torch.testing.assert_close(got.flatten(0, 1), want, atol=1e-8, rtol=0)
        got = soma_fit.rotation(flat, repeated, count.to(dev))
        assert got is not None
        torch.testing.assert_close(got, want, atol=1e-8, rtol=0)
