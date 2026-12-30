"""The conv kernels' epilogue: `act((conv(x) + bias) * scale + shift + res)`, against float32 PyTorch."""

from __future__ import annotations

import contextlib
import itertools
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks._optimize import conv_ops, ops
from fastforks.kernels import cudnn_hacc, vit_gemm
from fastforks.shared import cnn_kernels

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.gpu
CL, CL3 = torch.channels_last, torch.channels_last_3d
ACTS = {
    0: lambda y: y,
    1: F.relu,
    2: F.relu6,
    3: F.silu,
    4: F.hardswish,
    5: F.gelu,
    6: lambda y: F.gelu(y, approximate="tanh"),
    7: lambda y: F.leaky_relu(y, 0.2),
    8: F.leaky_relu,
    9: torch.sigmoid,
    10: torch.tanh,
    conv_ops.MISH: F.mish,
}


def _ints(g: torch.Generator, top: int, *shape: int) -> torch.Tensor:
    return torch.randint(-top, top + 1, shape, device="cuda", generator=g).half()


def _view(v: torch.Tensor, dim: int) -> torch.Tensor:
    return v.float().view(1, -1, *(1,) * (dim - 2))


@pytest.mark.parametrize("shape", [(2, 40, 13, 18), (1, 32, 6, 7, 9)])
def test_terms_are_exact_on_integers(shape: tuple[int, ...]) -> None:
    """Every combination of bias, scale, shift, residual and its place, for maps and volumes."""
    g, k, dim = torch.Generator("cuda").manual_seed(0), 24, len(shape)
    x = _ints(g, 2, *shape).contiguous(memory_format=CL if dim == 4 else CL3)
    w = _ints(g, 1, k, shape[1], *(3,) * (dim - 2))
    w = (w * (torch.rand_like(w, dtype=torch.float32) < 0.1)).contiguous(memory_format=CL if dim == 4 else CL3)
    conv, one = F.conv2d if dim == 4 else F.conv3d, (1,) * (dim - 2)
    plain = conv(x.float(), w.float(), None, one, one)
    b, scale, shift = _ints(g, 9, k), 2.0 ** _ints(g, 1, k).float(), _ints(g, 5, k).float()
    r = _ints(g, 9, *plain.shape).contiguous(memory_format=CL if dim == 4 else CL3)
    for use in itertools.product((False, True), repeat=5):
        bias, sc, sh, res = (t if u else None for t, u in zip((b, scale, shift, r), use, strict=False))
        after = use[4] and res is not None
        want = plain if bias is None else plain + _view(b, dim)
        want = want if sc is None else want * _view(scale, dim)
        want = want if sh is None else want + _view(shift, dim)
        want = want if res is None or after else want + r
        want = (want.relu() + r).relu() if after else want.relu()
        got = conv_ops.conv_fused(x, w, bias, res, one, one, 1, scale=sc, shift=sh, after=after)
        assert torch.equal(got.float(), want), use


@pytest.mark.parametrize("act", [0, 1, conv_ops.SLOPE])
def test_factors_and_residuals(act: int) -> None:
    """Factors behind a conv and `epilogue`, the residual of a depthwise conv, the leaky relu of any slope."""
    g, k = torch.Generator("cuda").manual_seed(act), 24
    x = _ints(g, 2, 2, 16, 13, 18).contiguous(memory_format=CL)
    w = _ints(g, 1, k, 16, 3, 3).contiguous(memory_format=CL)
    plain = F.conv2d(x.float(), w.float(), None, 1, 1)
    r = _ints(g, 9, *plain.shape).contiguous(memory_format=CL)
    wide, one = _ints(g, 3, 2, k + 8, 13, 18).contiguous(memory_format=CL), _ints(g, 3, 1, k, 1, 1)
    gain = 0.5 if act == conv_ops.SLOPE else 2.0

    def end(v: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(v, gain) if act == conv_ops.SLOPE else (v.relu() if act else v) * gain

    for times in (None, wide[:, 8:], wide[:, :k].contiguous(), one, wide[:, :1]):
        want = end(plain + r) * (1 if times is None else times.float())
        got = conv_ops.conv_fused(x, w, None, r, (1, 1), (1, 1), act, affine=(gain, 0.0), times=times)
        assert torch.equal(got.float(), want)
        if times is None or times.shape[1] == k:
            got = conv_ops.epilogue(plain.half(), None, r, act, affine=(gain, 0.0), times=times)
            assert torch.equal(got.float(), want)
    got = conv_ops.conv_fused(x, w, None, one, (1, 1), (1, 1), act, affine=(gain, 0.0), times=r)  # a residual per map
    assert torch.equal(got.float(), end(plain + one) * r)
    dw = _ints(g, 3, k, 1, 7, 7)
    want = end(F.conv2d(r.float(), dw.float(), None, 1, 3, 1, k) + r)
    got = conv_ops.dwconv(r, conv_ops.rsc(dw), None, (1, 1), (3, 3), act, affine=(gain, 0.0), res=r)
    assert torch.equal(got.float(), want)


@pytest.mark.parametrize(("act", "groups"), [*((a, 1) for a in ACTS), *((a, 64) for a in ACTS if a != conv_ops.MISH)])
def test_activations(act: int, groups: int) -> None:
    g = torch.Generator("cuda").manual_seed(act)
    x = torch.randn(1, 64, 31, 40, device="cuda", generator=g).half().contiguous(memory_format=CL)
    w = (torch.randn(64, 64 // groups, 3, 3, device="cuda", generator=g) / (576 / groups) ** 0.5).half()
    scale, shift = torch.rand(64, device="cuda", generator=g) * 3, torch.randn(64, device="cuda", generator=g)
    plain = F.conv2d(x.float(), w.float(), None, 2, 1, 1, groups)
    want = ACTS[act](plain * _view(scale, 4) + _view(shift, 4))
    if groups == 1:
        w = w.contiguous(memory_format=CL)
        got = conv_ops.conv_fused(x, w, None, None, (1, 1), (2, 2), act, scale=scale, shift=shift)
    else:
        rsc = w[:, 0].permute(1, 2, 0).contiguous()
        got = conv_ops.dwconv(x, rsc, None, (2, 2), (1, 1), act, scale=scale, shift=shift)
    torch.testing.assert_close(got.float(), want, rtol=2e-3, atol=1e-2 if groups == 1 else 2e-3)


@pytest.mark.parametrize("act", [a for a in ACTS if a])
def test_activations_keep_nan(act: int) -> None:
    """An overflow stays visible: fmaxf(NaN, 0) is 0."""
    x = torch.ones(1, 64, 9, 9, device="cuda", dtype=torch.half).contiguous(memory_format=CL)
    x[0, :, 4, 4] = torch.nan
    want = F.max_pool2d(x[:, :1].isnan().float(), 3, 1, 1).bool()
    w = torch.full((64, 64, 3, 3), 1e-3, device="cuda", dtype=torch.half).contiguous(memory_format=CL)
    got = [conv_ops.conv_fused(x, w, None, None, (1, 1), (1, 1), act)]
    if act != conv_ops.MISH:
        got.append(conv_ops.dwconv(x, w[:, 0].permute(1, 2, 0).contiguous(), None, (1, 1), (1, 1), act))
    for y in got:
        assert torch.equal(y.isnan(), want.expand_as(y))


@pytest.mark.parametrize(("k", "n", "rows"), [(60, 60, 600), (180, 360, 300), (360, 180, 300), (64, 40, 7000)])
def test_linear_terms_are_exact_on_integers(k: int, n: int, rows: int) -> None:
    """The residual and the factors of `linear`, also where two rows of 8 i + 4 channels are one aligned row."""
    g = torch.Generator("cuda").manual_seed(k)
    x, w, b = _ints(g, 2, 2, rows, k), _ints(g, 1, n, k), _ints(g, 9, n)
    r, t = _ints(g, 9, 2, rows, n), _ints(g, 3, 2, rows, n)
    # a part of a larger tensor, 8 bytes past a multiple of 16: rows of 60 channels from an odd row on
    r8, t8 = (torch.cat((v.new_zeros(4), v.flatten()))[4:].view_as(v) for v in (r, t))
    y = F.linear(x.float(), w.float(), b.float())
    with torch.inference_mode():
        for res, times in ((None, None), (r, None), (None, t), (r, t), (r8, None), (r8, t8)):
            want = (y if res is None else y + r).relu() * (1 if times is None else t)
            assert torch.equal(conv_ops.linear(x, w, b, res, act=1, times=times).float(), want)
            out = x.new_empty(2 * rows, n)
            assert torch.equal(conv_ops.linear(x.flatten(0, 1), w, b, act=1, out=out).float(), y.flatten(0, 1).relu())


@pytest.mark.parametrize("res", [False, True])
def test_large_pointwise_conv_adds_the_bias_once(*, res: bool) -> None:
    """2.1e9 multiply-adds: on an AMD GPU the product comes from PyTorch and the kernel runs the epilogue."""
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(1, 1024, 64, 128, generator=g, device="cuda").half().contiguous(memory_format=CL)
    w = (torch.randn(256, 1024, 1, 1, generator=g, device="cuda") / 32).half()
    b = 4 * torch.randn(256, generator=g, device="cuda").half()
    r = torch.randn(1, 256, 64, 128, generator=g, device="cuda").half().contiguous(memory_format=CL) if res else None
    got = conv_ops.conv_fused(x, w, b, r, (0, 0), (1, 1), 0)
    want = F.conv2d(x.float(), w.float(), b.float()) + (0 if r is None else r.float())
    assert (got.float() - want).abs().max() < 0.03


def test_linear_mish_with_factors() -> None:
    g = torch.Generator("cuda").manual_seed(0)
    x, w, t = _ints(g, 1, 300, 64), _ints(g, 1, 96, 64), _ints(g, 3, 300, 96)
    want = F.mish(F.linear(x.float(), w.float())) * t
    with torch.inference_mode():
        got = conv_ops.linear(x, w, act=conv_ops.MISH, times=t)
    torch.testing.assert_close(got.float(), want, rtol=2e-3, atol=2e-3)


def test_copy_into_from_one_pixel() -> None:
    src = torch.randn(3, 8, device="cuda").half()
    out = torch.zeros(3, 16, 1, 1, device="cuda").half().contiguous(memory_format=CL)
    conv_ops.copy_into(out[:, 8:], src.view(3, 8, 1, 1))
    assert torch.equal(out[:, 8:, 0, 0], src)


def test_gated_linear_unit_without_activation() -> None:
    g = torch.Generator("cuda").manual_seed(0)
    x, w, b = _ints(g, 1, 300, 64), _ints(g, 1, 96, 64), _ints(g, 3, 96)
    up, gate = F.linear(x.float(), w.float(), b.float()).chunk(2, -1)
    got = vit_gemm.load(x.device).gemm(x, vit_gemm.swiglu_rows(w), vit_gemm.swiglu_rows(b), glu=True)
    assert torch.equal(got.float(), (up * gate).half().float())


@pytest.mark.parametrize(
    ("c", "ksize", "stride", "dil", "hw"),
    [
        (1024, 3, 1, 12, (33, 65)),
        (304, 3, 1, 1, (64, 96)),
        (64, 5, 2, 2, (31, 40)),
        (32, (1, 21), 1, 1, (17, 40)),
        (40, (11, 1), 1, 1, (17, 40)),
        (8, 7, 1, 1, (1, 1)),
        (2048, 2, 2, 1, (6, 9)),
    ],
)
def test_depthwise_is_exact_on_integers(
    c: int, ksize: int | tuple[int, int], stride: int, dil: int, hw: tuple[int, int]
) -> None:
    g, (r, s) = torch.Generator("cuda").manual_seed(0), (ksize, ksize) if isinstance(ksize, int) else ksize
    x = _ints(g, 5, 2, c, *hw).contiguous(memory_format=CL)
    w, b = _ints(g, 3, c, 1, r, s), _ints(g, 9, c)
    scale, shift, pad = 2.0 ** _ints(g, 1, c).float(), _ints(g, 5, c).float(), (dil * (r // 2), dil * (s // 2))
    want = F.conv2d(x.float(), w.float(), b.float(), stride, pad, dil, c)
    rsc, at = w[:, 0].permute(1, 2, 0).contiguous(), ((stride, stride), pad)
    assert torch.equal(conv_ops.dwconv(x, rsc, b, *at, 0, (dil, dil)).float(), want)
    got = conv_ops.dwconv(x, rsc, b, *at, 1, (dil, dil), scale=scale, shift=shift)
    assert torch.equal(got.float(), (want * _view(scale, 4) + _view(shift, 4)).relu())


@pytest.mark.parametrize(
    "conv",
    [
        torch.nn.Conv2d(3, 64, 7, 2, 3),  # its input is zero-padded to 8 channels
        torch.nn.Conv2d(3, 32, 3, 2, 1),  # cuDNN
        torch.nn.Conv2d(64, 150, 1),  # output channels zero-padded
        torch.nn.Conv2d(64, 127, 3, padding=1, bias=False),
        torch.nn.Conv2d(64, 48, 3, 2, 3, 3),  # dilated
        torch.nn.Conv2d(30, 64, 3, padding=2, dilation=2),  # torch's own conv
        torch.nn.Conv2d(64, 64, 3, padding=1, groups=64),
        torch.nn.Conv2d(12, 12, 3, padding=1, groups=12),
        torch.nn.Conv3d(32, 28, 3, padding=1),
        torch.nn.Conv3d(8, 8, 3, padding=1),  # cuDNN
        torch.nn.ConvTranspose2d(32, 24, 4, 2, 1),
    ],
    ids=lambda m: str(m).replace(" ", ""),
)
def test_conv_ep(conv: torch.nn.Module) -> None:
    """`cnn_kernels.conv_ep` of every kind of conv: bias, BatchNorm, residual, activation, output into a buffer."""
    dev, relu = torch.device("cuda"), cnn_kernels.ACT["relu"]
    cnn_kernels.load(dev)
    torch.manual_seed(0)
    m = torch.nn.Sequential(conv).to(dev).eval()
    dim = conv.weight.dim()
    bn = (torch.nn.BatchNorm2d if dim == 4 else torch.nn.BatchNorm3d)(conv.out_channels).to(dev).eval()
    torch.nn.init.uniform_(bn.weight, 0.5, 2)
    torch.nn.init.normal_(bn.bias)
    size = (2, conv.in_channels, 24, 40) if dim == 4 else (2, conv.in_channels, 6, 12, 20)
    x = torch.randn(size, device=dev).half().contiguous(memory_format=cnn_kernels.memory_format(dim))
    with torch.inference_mode():
        y = m(x.float())
        yn, r = bn(y), torch.randn_like(y).half().contiguous(memory_format=cnn_kernels.memory_format(dim))
        affine = cnn_kernels.bn_affine(bn, conv)
        cnn_kernels.prepare_convs(m)
        cases = [(m(x), y), (cnn_kernels.conv_ep(conv, x, *affine, relu), yn.relu())]
        if conv.out_channels % 8 == 0:
            cases += [
                (cnn_kernels.conv_ep(conv, x, *affine, relu, r=r), (yn + r).relu()),
                (cnn_kernels.conv_ep(conv, x, *affine, relu, r=r, after=True), (yn.relu() + r).relu()),
            ]
        if dim == 4 and conv.weight.shape[0] % 8 == 0 and not isinstance(conv, torch.nn.ConvTranspose2d):
            k, n = conv.weight.shape[0], conv.out_channels
            buf = torch.full((2, k + 16, *y.shape[2:]), 7.0, device=dev, dtype=torch.half).to(memory_format=CL)
            assert cnn_kernels.conv_ep(conv, x, act=relu, out=buf[:, 8:]).shape[1] == k
            assert (buf[:, :8] == 7).all()
            assert (buf[:, 8 + k :] == 7).all()
            assert not buf[:, 8 + n : 8 + k].any()
            cases.append((buf[:, 8 : 8 + n], y.relu()))
    for got, want in cases:
        assert got.dtype == torch.float16
        torch.testing.assert_close(got.float(), want, rtol=1e-2, atol=1e-2)


@torch.inference_mode()
@pytest.mark.parametrize(("k", "out"), [(28, None), (32, None), (40, 1)])
def test_fused_conv_of_a_module(k: int, out: int | None) -> None:
    """Padded and cut outputs, a dilation, a residual; `exact` sums are closer. Weights that fit are shared."""
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(640, k, 3, padding=2, dilation=2, device="cuda").half().to(memory_format=CL)
    x = torch.rand(1, 640, 24, 30, device="cuda").half().contiguous(memory_format=CL)
    want = F.conv2d(x.float(), conv.weight.float(), conv.bias.float(), padding=2, dilation=2)[:, :out]
    res = torch.randn_like(want).half().contiguous(memory_format=CL) if want.shape[1] % 8 == 0 else None
    want = F.leaky_relu(want if res is None else want + res.float(), 0.2)
    errors = []
    for exact in (True, False):
        fused = conv_ops.FusedConv(conv, out=out, exact=exact)
        got = fused(x, res=res)
        assert got.shape == want.shape
        errors.append(float((got.float() - want).abs().mean() / want.abs().mean()))
    assert errors[0] <= errors[1] < 2e-3, errors  # equal on Ampere
    assert (fused.w.data_ptr() == conv.weight.data_ptr()) == (k == 32)


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("c", [40, 28, 14, 27])  # 8, 4, 2 and 1 channels per thread
def test_epilogue_alone(c: int, act: int) -> None:
    """`conv_ops.epilogue`: any number of channels, slices, in place, volumes; its padding stays as it is."""
    g = torch.Generator("cuda").manual_seed(act)
    unit = torch.randn(3, c, device="cuda", generator=g)
    b, scale, shift = unit[0].half(), unit[1].contiguous(), unit[2].contiguous()
    for shape in ((2, c + 8, 13, 18), (2, c, 5, 6, 7)):
        cl, dim = CL if len(shape) == 4 else CL3, len(shape)
        x, r = (torch.randn(shape, device="cuda", generator=g).half().contiguous(memory_format=cl) for _ in "xr")
        old, part = x.clone(), slice(0, c)
        x, r = x[:, part], r[:, part]
        plain = (x.float() + _view(b, dim)) * _view(scale, dim) + _view(shift, dim)
        want, wide = ACTS[act](plain + r), ACTS[act](plain) + r
        got = conv_ops.epilogue(x, b, r, act, scale=scale, shift=shift)
        torch.testing.assert_close(got.float(), want, rtol=2e-3, atol=2e-3)
        misfit = pytest.raises(ValueError, match="activation")  # relu(mish + r)
        with misfit if act == conv_ops.MISH else contextlib.nullcontext():
            got = conv_ops.epilogue(x, b, r, act, scale=scale, shift=shift, after=True)
            torch.testing.assert_close(got.float(), wide.relu(), rtol=2e-3, atol=4e-3)
        torch.testing.assert_close(conv_ops.epilogue(x, act=act).float(), ACTS[act](x.float()), rtol=2e-3, atol=2e-3)
        assert conv_ops.epilogue(x, b, r, act, scale=scale, shift=shift, out=x) is x
        torch.testing.assert_close(x.float(), want, rtol=2e-3, atol=2e-3)
        if dim == 4:
            assert torch.equal(x._base[:, c:] if x._base is not None else old[:, c:], old[:, c:])


SLOPE = 0.3
REFERENCE = ACTS | {conv_ops.SLOPE: lambda y: F.leaky_relu(y, SLOPE)}
_ONE = (1, 1)
_FEW, _KNOWN = range(conv_ops.GELU_TANH + 1), range(conv_ops.TANH + 1)


def _fused_module(x: torch.Tensor, w: torch.Tensor, act: int) -> torch.Tensor:
    fc = torch.nn.Linear(*w.shape[::-1], bias=False)
    fc.weight = torch.nn.Parameter(w, requires_grad=False)
    conv_ops.fuse_linears(fc, every=True)
    return vars(fc)["fused"](x, fc.weight, None, act=act)


# every entry that takes a code: shapes of x and the weight, PyTorch's op, ours (x, w, act, slope), the codes it knows
ENTRIES: dict[str, tuple[tuple[int, ...], tuple[int, ...], Callable, Callable, object]] = {
    "conv_fused": (
        (2, 32, 9, 8), (16, 32, 3, 3), F.conv2d,
        lambda x, w, a, s: conv_ops.conv_fused(x, w, None, None, (0, 0), _ONE, a, **s), REFERENCE,
    ),
    "conv_fused, bricks": (
        (1, 16, 6, 7, 8), (16, 16, 3, 3, 3), lambda x, w: F.conv3d(x, w, padding=1),
        lambda x, w, a, s: conv_ops.conv_fused(x, w, None, None, (1,) * 3, (1,) * 3, a, **s), REFERENCE,
    ),
    "conv_fused, volumes": (
        (1, 16, 6, 7, 8), (16, 16, 3, 1, 1), F.conv3d,
        lambda x, w, a, s: conv_ops.conv_fused(x, w, None, None, (0,) * 3, (1,) * 3, a, **s), REFERENCE,
    ),
    "conv_brick": (
        (1, 16, 6, 7, 8), (16, 16, 3, 3, 3), lambda x, w: F.conv3d(x, w, padding=1),
        lambda x, w, a, _: conv_ops.conv_brick([conv_ops.Voxels(x)], w, act=a)[0], _KNOWN,
    ),
    "Deconv": (
        (2, 32, 9, 8), (32, 16, 2, 2), lambda x, w: F.conv_transpose2d(x, w, stride=2),
        lambda x, w, a, _: conv_ops.Deconv(w, (0, 0), (2, 2))(x, act=a), _KNOWN,
    ),
    "cudnn_hacc, cuDNN": (
        (2, 12, 9, 8), (12, 12, 1, 5), F.conv2d,
        lambda x, w, a, s: cudnn_hacc.load(x.device).conv(x, w, None, (0, 0), _ONE, act=a, **s), REFERENCE,
    ),
    "epilogue": (
        (2, 27, 9, 8), (1,), lambda x, _: x,
        lambda x, _, a, s: conv_ops.epilogue(x, act=a, **s), REFERENCE,
    ),
    "lin": ((40, 32), (16, 32), F.linear, lambda x, w, a, _: conv_ops.lin(x, w, act=a), ACTS),
    "linear": ((40, 32), (16, 32), F.linear, lambda x, w, a, _: conv_ops.linear(x, w, act=a), ACTS),
    "linear, pairs of rows": (
        (600, 180), (60, 180), F.linear, lambda x, w, a, _: conv_ops.linear(x, w, act=a, every=True), ACTS,
    ),
    "fuse_linears": ((40, 32), (16, 32), F.linear, lambda x, w, a, _: _fused_module(x, w, a), ACTS),
    "dwconv": (
        (2, 32, 9, 8), (32, 1, 3, 3), lambda x, w: F.conv2d(x, w, groups=32),
        lambda x, w, a, s: conv_ops.dwconv(x, conv_ops.rsc(w), None, act=a, **s), {*_KNOWN, conv_ops.SLOPE},
    ),
    "gconv": (
        (2, 32, 9, 8), (32, 16, 3, 3), lambda x, w: F.conv2d(x, w, groups=2),
        lambda x, w, a, _: ops.gconv(x, w, None, _ONE, (0, 0), 2, a), ACTS,
    ),
    "dwmult": (
        (2, 16, 9, 8), (32, 1, 3, 3), lambda x, w: F.conv2d(x, w, groups=16),
        lambda x, w, a, _: ops.dwmult(x, conv_ops.rsc(w), None, _ONE, (0, 0), a), _FEW,
    ),
    "stem_direct": (
        (2, 3, 19, 18), (32, 3, 3, 3), lambda x, w: F.conv2d(x, w, stride=2),
        lambda x, w, a, _: ops.stem_direct(x, w.permute(2, 3, 1, 0).contiguous(), None, (2, 2), (0, 0), a), _FEW,
    ),
    "stem_pool": (
        (2, 3, 19, 18), (32, 3, 3, 3), lambda x, w: F.conv2d(x, w, stride=2),
        lambda x, w, a, _: ops.stem_pool(
            x, w.permute(2, 3, 1, 0).contiguous(), None, (2, 2), (0, 0), a, 1, 1, 0, ceil=False
        ),
        range(conv_ops.HARDSWISH + 1),
    ),
}  # fmt: skip


@pytest.mark.parametrize("act", [-1, *REFERENCE, conv_ops.MISH + 1])
@pytest.mark.parametrize("entry", ENTRIES)
def test_no_code_is_taken_for_another(entry: str, act: int) -> None:
    """Each entry computes the activation of a code or raises a ValueError."""
    shape, weight, reference, ours, known = ENTRIES[entry]
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(shape, device="cuda", generator=g).half()
    w = (torch.randn(weight, device="cuda", generator=g) * 2 / torch.Size(weight[1:]).numel() ** 0.5).half()
    if len(shape) > 2 and not entry.startswith("stem"):
        cl = CL if len(shape) == 4 else CL3
        x = x.contiguous(memory_format=cl)
        w = w.contiguous(memory_format=cl) if len(weight) == len(shape) and entry != "Deconv" else w
    slope = {"affine": (SLOPE, 0.0)} if act == conv_ops.SLOPE else {}
    if act not in known:
        with pytest.raises(ValueError, match="activation"):
            ours(x, w, act, slope)
        return
    want = REFERENCE[act](reference(x.float(), w.float()))
    torch.testing.assert_close(ours(x, w, act, slope).float(), want, rtol=4e-3, atol=1e-2)
    if act == conv_ops.SLOPE:
        with pytest.raises(ValueError, match="activation"):  # a leaky relu without its slope
            ours(x, w, act, {})


def test_epilogue_rejects_misfits() -> None:
    x = torch.zeros(1, 16, 4, 4, device="cuda", dtype=torch.half).contiguous(memory_format=CL)
    for kw in ({"bias": x[0, :8, 0, 0].contiguous()}, {"res": x[:, :8]}, {"out": x.contiguous()}, {"out": x.float()}):
        with pytest.raises(ValueError, match="epilogue"):
            conv_ops.epilogue(x, **kw)


def test_empty_inputs_and_too_small_maps() -> None:
    """No images, rows or planes (an image pair without matches): an empty result. A map below the filter: an error."""
    x = torch.empty(0, 32, 5, 6, device="cuda").half().contiguous(memory_format=CL)
    w = torch.ones(16, 32, 3, 3, device="cuda").half().contiguous(memory_format=CL)
    b, one = torch.ones(16, device="cuda").half(), (1, 1)
    assert conv_ops.conv_fused(x, w, b, None, one, one, 1).shape == (0, 16, 5, 6)
    assert cudnn_hacc.conv_half_acc(x, w, b, one, one).shape == (0, 16, 5, 6)
    assert conv_ops.Deconv(w.transpose(0, 1), one, (2, 2), one)(x, b).shape == (0, 16, 10, 12)
    for f in (conv_ops.lin, conv_ops.linear):
        assert f(x.view(0, 32), w[..., 0, 0].contiguous(), b).shape == (0, 16)
    for taps in ((3, 3, 3), (3, 1, 1)):  # the brick conv, and the other one
        v = torch.ones(16, 32, *taps, device="cuda").half().contiguous(memory_format=CL3)
        x = torch.empty(0, 32, 4, 5, 6, device="cuda").half().contiguous(memory_format=CL3)
        pad = tuple(t // 2 for t in taps)
        assert conv_ops.conv_fused(x, v, b, None, pad, (1, 1, 1), 0).shape == (0, 16, 4, 5, 6)
        x = torch.ones(1, 32, 1, 2, 2, device="cuda").half().contiguous(memory_format=CL3)
        with pytest.raises(ValueError, match="smaller than the filter"):
            conv_ops.conv_fused(x, v, b, None, (0, 0, 0), (1, 1, 1), 0)
    x = torch.ones(1, 32, 2, 9, device="cuda").half().contiguous(memory_format=CL)
    with pytest.raises(ValueError, match="smaller than the filter"):
        conv_ops.conv_fused(x, w, b, None, (0, 0), one, 0)


@pytest.mark.parametrize("channels", [(16, 8), (160, 192)])
@pytest.mark.parametrize(("size", "padding", "extra"), [(3, 1, 1), (3, 0, 0), (4, 1, 0), (5, 2, 1)])
def test_deconv_reads_only_its_input(channels: tuple[int, int], size: int, padding: int, extra: int) -> None:
    """The last columns' filters reach beyond the map: not into the next row, nor into the NaN behind the last one."""
    (c, k), h, wide = channels, 7, 9
    g = torch.Generator("cuda").manual_seed(0)
    memory = torch.full((3, h, wide, c), torch.nan, device="cuda", dtype=torch.half)
    memory[1] = _ints(g, 8, h, wide, c)
    x, w = memory[1:2].permute(0, 3, 1, 2), _ints(g, 2, c, k, size, size)
    want = F.conv_transpose2d(x.float(), w.float(), stride=2, padding=padding, output_padding=extra)
    y = conv_ops.Deconv(w, (padding,) * 2, (2, 2), (extra,) * 2)(x)
    torch.testing.assert_close(y.float(), want, rtol=4e-3, atol=1e-2)


@pytest.mark.parametrize("terms", ["none", "bias", "all"])
def test_deconv_by_cudnn_as_on_a_jetson_orin(monkeypatch: pytest.MonkeyPatch, terms: str) -> None:
    """cuDNN and the epilogue give what our kernel gives: into a new map, and into a slice of a wider one."""
    g = torch.Generator("cuda").manual_seed(0)
    x, w = _ints(g, 4, 2, 256, 7, 9).contiguous(memory_format=CL), _ints(g, 2, 256, 264, 4, 4) / 16
    b, res = _ints(g, 8, 264), _ints(g, 8, 2, 264, 14, 18).contiguous(memory_format=CL)
    more = {"none": {}, "bias": {"bias": b}, "all": {"bias": b, "res": res, "act": conv_ops.GELU}}[terms]
    want = F.conv_transpose2d(x.float(), w.float(), None if terms == "none" else b.float(), 2, 1)
    want = F.gelu(want + res.float()) if terms == "all" else want
    for orin in (False, True):
        monkeypatch.setattr(conv_ops, "_orin", lambda _, orin=orin: orin)
        deconv = conv_ops.Deconv(w, (1, 1), (2, 2))
        assert deconv.cudnn is orin
        wide = torch.zeros(2, 280, 14, 18, device="cuda").half().contiguous(memory_format=CL)
        for y in (deconv(x, **more), deconv(x, **more, out=wide[:, 8:272])):
            torch.testing.assert_close(y.float(), want, rtol=4e-3, atol=2e-2)
        assert not wide[:, :8].any()
        assert not wide[:, 272:].any()


def test_a_plane_padded_in_depth() -> None:
    """The one output plane lies in the padding."""
    x = torch.ones(1, 16, 1, 5, 6, device="cuda").half().contiguous(memory_format=CL3)
    w = torch.ones(16, 16, 1, 1, 2, device="cuda").half().contiguous(memory_format=CL3)
    assert not conv_ops.conv_fused(x, w, None, None, (1, 0, 0), (3, 1, 1), 0).any()


def test_empty_batches() -> None:
    """An empty map of the right size, as from PyTorch's functions."""
    x = torch.empty(0, 32, 9, 9, device="cuda", dtype=torch.float16)
    for m in (torch.nn.Conv2d(32, 64, 3, 2, 1), torch.nn.ConvTranspose2d(32, 64, 4, 2, 1)):
        net = torch.nn.Sequential(m, torch.nn.ReLU()).cuda().half()
        want = net(x).shape
        assert cudnn_hacc.route_convs(net.modules()) == 1
        assert net(x).shape == want
    assert conv_ops.epilogue(x, act=1).shape == x.shape
    assert conv_ops.maxpool(x, [3, 3], [2, 2], [1, 1]).shape == (0, 32, 5, 5)
    assert conv_ops.dwconv(x, torch.empty(3, 3, 32, device="cuda").half(), None, [1, 1], [1, 1], 0).shape == x.shape
