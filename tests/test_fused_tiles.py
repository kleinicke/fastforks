"""Every tile of the shared conv / GEMM kernel (`fused_conv.h`), bit for bit: small integers sum exactly in fp16."""

from __future__ import annotations

import functools
import itertools
from typing import TYPE_CHECKING, NamedTuple

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.kernels import current_stream
from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import Deconv, conv_fused
from fastforks.kernels import ffs_cutlass, fvm_conv, gru_conv, sr_conv
from fastforks.kernels._gemm import _FULL_RATE, _HALF_RATE, ACC32

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class Geometry(NamedTuple):
    """A convolution; `ldx`: the channels of x's buffer, 0 = C."""

    n: int
    h: int
    w: int
    c: int
    k: int
    rs: tuple[int, int]
    pad: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    ldx: int = 0


GEOMETRIES = [
    Geometry(1, 37, 49, 64, 128, (3, 3), (1, 1)),
    Geometry(3, 17, 31, 40, 72, (3, 3), (1, 1), (2, 2), ldx=48),
    Geometry(2, 19, 23, 40, 32, (3, 3), (1, 1), ldx=64),
    Geometry(2, 20, 13, 24, 136, (1, 5), (0, 2)),
    Geometry(2, 13, 20, 32, 8, (7, 1), (3, 0), (1, 2), ldx=64),
    Geometry(1, 64, 96, 8, 64, (32, 32), (0, 0), (32, 32)),
    Geometry(1, 64, 96, 16, 200, (32, 32), (0, 0), (32, 32)),
    Geometry(1, 63, 65, 8, 24, (3, 3), (1, 1), (2, 2)),
    Geometry(2, 21, 30, 16, 40, (3, 3), (1, 1)),
    Geometry(2, 33, 40, 8, 96, (7, 7), (3, 3), (2, 2), ldx=16),
    Geometry(1, 40, 40, 72, 40, (16, 16), (15, 15), (8, 8)),
    Geometry(1, 1, 1, 264, 264, (1, 1), (0, 0)),
    Geometry(1, 311, 1, 1032, 392, (1, 1), (0, 0), ldx=1040),
    Geometry(2, 33, 47, 40, 64, (3, 3), (4, 2), dilation=(4, 2)),
    Geometry(1, 65, 38, 64, 24, (3, 5), (12, 0), (2, 1), (12, 3)),
    Geometry(1, 41, 52, 8, 32, (3, 3), (2, 2), dilation=(2, 2)),
    Geometry(2, 26, 33, 8, 40, (1, 3), (0, 1)),
    Geometry(2, 26, 33, 8, 24, (3, 1), (1, 0)),
    Geometry(1, 26, 33, 8, 16, (1, 2), (0, 0)),
    Geometry(1, 26, 33, 16, 24, (2, 1), (0, 0)),
    Geometry(1, 26, 33, 8, 40, (5, 1), (2, 0)),
    Geometry(1, 26, 33, 8, 40, (2, 3), (1, 1)),
    Geometry(1, 26, 33, 16, 24, (17, 17), (8, 8)),
    Geometry(2, 31, 27, 48, 48, (3, 3), (1, 1), (2, 1), ldx=64),
    Geometry(1, 23, 30, 80, 96, (3, 3), (2, 2), dilation=(2, 2)),
    Geometry(1, 26, 33, 48, 144, (1, 3), (0, 1)),
    Geometry(1, 26, 33, 56, 104, (5, 1), (2, 0)),
    Geometry(2, 26, 33, 24, 192, (2, 2), (1, 0), (2, 2)),
]


class Case(NamedTuple):
    """NHWC maps, `w` [K, R, S, C]; `y` has 8 more channels than the output where the library can store a slice."""

    g: Geometry
    x: torch.Tensor
    w: torch.Tensor
    b: torch.Tensor
    r: torch.Tensor | None
    y: torch.Tensor


def _cl(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.permute(0, 3, 1, 2)


def _fvm(q: Case, tile: int) -> None:
    g, res = q.g, 0 if q.r is None else q.r.data_ptr()
    ptrs = q.x.data_ptr(), q.w.data_ptr(), q.b.data_ptr(), 0, 0, res, q.y.data_ptr(), 0, 0, 0
    dims = g.n, g.h, g.w, g.c, g.k, *g.rs, *g.pad, *g.stride, *g.dilation
    args = fvm_conv.FUSED.pack(*ptrs, tile, *dims, 0, 0, g.ldx, q.y.shape[-1], 0, 1, 0, 1.0, 0.0)
    assert fvm_conv.load(q.x.device).conv_fused(args, current_stream()) == 0


def _ffs(q: Case, _tile: int) -> None:
    y = _cl(q.y[..., : q.g.k])
    lib = ffs_cutlass.load(q.x.device)
    lib.conv2d(_cl(q.x), _cl(q.w), q.b, pad=q.g.pad, stride=q.g.stride, res=_cl(q.r), out=y)


def _sr(q: Case, _tile: int) -> None:
    x, y = _cl(q.x[..., : q.g.c]), _cl(q.y[..., : q.g.k])
    sr_conv.load(q.x.device).conv(x, _cl(q.w), q.b, y, scale=1.0, residual=_cl(q.r))


class Lib(NamedTuple):
    """A library: its launch, what it takes (geometries; x and y as slices of wider buffers)."""

    run: Callable[[Case, int], None]
    takes: Callable[[Geometry], bool] = lambda g: True  # noqa: ARG005
    wide_x: bool = False
    wide_y: bool = False


LIBS = {
    "fvm_conv": Lib(_fvm, wide_x=True, wide_y=True),
    "ffs_cutlass": Lib(_ffs, lambda g: g.dilation == (1, 1), wide_y=True),
    "sr_conv": Lib(
        _sr,
        lambda g: (g.rs, g.pad, g.stride, g.dilation) == ((3, 3), (1, 1), (1, 1), (1, 1)),
        wide_x=True,
        wide_y=True,
    ),
}


VOLUME = {"fvm_conv", "ffs_cutlass"}  # with 3-D convs, and up to 21 taps per axis instead of 16
TILES = [*_HALF_RATE, *(t + ACC32 for t in _HALF_RATE | _FULL_RATE)]


def _ints(g: torch.Generator, top: int, *shape: int) -> torch.Tensor:
    return torch.randint(-top, top + 1, shape, device="cuda", generator=g).half()


@pytest.mark.gpu
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("name", LIBS)
def test_tile_is_exact_on_integers(name: str, tile: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """All geometries, with a bias, a residual and channel-slice buffers."""
    lib = LIBS[name]
    if name != "fvm_conv":
        monkeypatch.setattr(f"fastforks.kernels.{name}.tile", lambda *_a, **_k: tile)
    g = torch.Generator("cuda").manual_seed(0)
    ints = functools.partial(_ints, g)

    for q, res in itertools.product(GEOMETRIES, (False, True)):
        if not lib.takes(q) or (max(q.rs) == 17 and name not in VOLUME):
            continue
        x, w, b = ints(2, q.n, q.h, q.w, (lib.wide_x and q.ldx) or q.c), ints(1, q.k, *q.rs, q.c), ints(9, q.k)
        w *= torch.rand(w.shape, device="cuda", generator=g) < 200 / (q.rs[0] * q.rs[1] * q.c)  # |y| < 2048
        want = F.conv2d(_cl(x[..., : q.c]).float(), _cl(w).float(), b.float(), q.stride, q.pad, q.dilation)
        want = want.permute(0, 2, 3, 1).round()  # cuDNN takes a transform for 17 x 17 on an A100
        r = ints(9, *want.shape) if res else None
        y = torch.full((*want.shape[:3], q.k + 8 * lib.wide_y), 7.0, device="cuda", dtype=torch.half)
        lib.run(Case(q, x, w, b, r, y), tile)
        assert torch.equal(y[..., : q.k].float(), want if r is None else want + r), q
        assert (y[..., q.k :] == 7).all(), q


@pytest.fixture
def force_tile(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[int], None]]:
    """Makes `conv_ops` launch the given tile; it caches its own choice with the conv's geometry."""

    def force(tile: int) -> None:
        monkeypatch.setattr(conv_ops, "tile", lambda *_a, **_k: tile)
        conv_ops._geometry.cache_clear()

    yield force
    conv_ops._geometry.cache_clear()


@pytest.mark.gpu
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize(("c", "rs"), [(1024, 1), (8, 12)])
def test_sums_beyond_fp16(c: int, rs: int, tile: int, exact: bool, force_tile: Callable[[int], None]) -> None:  # noqa: FBT001
    """A scale brings sums of up to 2 * 65504 back into the range; larger ones are right or inf, never NaN."""
    if exact and tile >= ACC32:
        pytest.skip("exact: of the fp16 sums")
    force_tile(tile)
    cl = torch.channels_last
    v = torch.tensor([2, 48, 80, 112, 400, float("inf"), float("nan")], device="cuda")
    v = torch.cat([v, -v]).view(-1, 1, 1, 1)
    x = v.expand(-1, c, rs, rs).half().contiguous(memory_format=cl)
    w = torch.ones(40, c, rs, rs, device="cuda").half().contiguous(memory_format=cl)
    scale = torch.full((40,), 1 / 64, device="cuda")
    want = v.expand(-1, 40, 1, 1) * (c * rs * rs) / 64
    y = conv_fused(x, w, None, None, (0, 0), (1, 1), 0, scale=scale, exact=exact)
    if tile < ACC32:
        want = torch.where((want.abs() > 2 * 65504 / 64) & y.isinf(), want.sign() * torch.inf, want)
    assert torch.equal(y.float().nan_to_num(-1.0, 9e9, -9e9), want.nan_to_num(-1.0, 9e9, -9e9))


# N, C, D, H, W -> K; filter, padding, stride
VOLUMES = [
    ((2, 32, 9, 14, 21), 32, (3, 3, 3), (1, 1, 1), (1, 1, 1)),
    ((1, 40, 12, 9, 17), 72, (3, 3, 3), (1, 1, 1), (2, 2, 2)),
    ((1, 32, 21, 8, 11), 32, (17, 1, 1), (8, 0, 0), (1, 1, 1)),
    ((2, 32, 7, 10, 19), 32, (1, 1, 17), (0, 0, 8), (1, 1, 1)),
    ((1, 24, 10, 11, 12), 136, (3, 3, 1), (1, 1, 0), (1, 1, 1)),
    ((1, 16, 6, 7, 8), 48, (2, 2, 2), (1, 1, 1), (1, 1, 1)),
    ((1, 64, 6, 7, 8), 24, (1, 1, 1), (0, 0, 0), (1, 1, 1)),
    ((2, 8, 9, 14, 21), 16, (3, 3, 3), (1, 1, 1), (1, 1, 1)),
    ((1, 8, 12, 9, 17), 40, (5, 2, 3), (2, 1, 1), (2, 1, 2)),
    ((1, 8, 12, 9, 17), 8, (4, 1, 1), (0, 0, 0), (4, 1, 1)),
    ((1, 8, 12, 9, 17), 24, (3, 1, 3), (1, 0, 1), (1, 1, 1)),
    ((2, 16, 9, 14, 21), 16, (3, 3, 3), (1, 1, 1), (1, 1, 1)),
    ((1, 16, 9, 14, 21), 24, (3, 1, 2), (1, 0, 0), (1, 1, 1)),
    ((2, 16, 12, 14, 21), 40, (1, 5, 5), (0, 2, 2), (1, 2, 1)),
    ((1, 48, 9, 14, 21), 48, (3, 3, 3), (1, 1, 1), (1, 2, 1)),
    ((2, 40, 9, 7, 8), 96, (5, 1, 1), (2, 0, 0), (1, 1, 1)),
    ((1, 80, 9, 7, 8), 144, (3, 1, 2), (1, 0, 1), (2, 1, 1)),
]


@pytest.mark.gpu
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("name", sorted(VOLUME))
def test_3d_tile_is_exact_on_integers(name: str, tile: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """3-D convs with a residual, and `ffs_cutlass`'s gate."""
    module = "fastforks._optimize.conv_ops" if name == "fvm_conv" else f"fastforks.kernels.{name}"
    monkeypatch.setattr(f"{module}.tile", lambda *_a, **_k: tile)
    ints, cl3 = functools.partial(_ints, torch.Generator("cuda").manual_seed(0)), torch.channels_last_3d
    ffs = ffs_cutlass.load(torch.device("cuda"))
    for shape, k, trs, pad, stride in VOLUMES:
        x, b = ints(2, *shape).contiguous(memory_format=cl3), ints(9, k)
        w = ints(1, k, shape[1], *trs)
        w = (w * (torch.rand_like(w, dtype=torch.float32) < 200 / w[0].numel())).contiguous(memory_format=cl3)
        want = F.conv3d(x.float(), w.float(), b.float(), stride, pad)
        r = ints(9, *want.shape).contiguous(memory_format=cl3)
        if name == "fvm_conv":
            assert torch.equal(conv_fused(x, w, b, r, pad, stride, 1).float(), (want + r).relu()), (shape, k, trs)
        else:
            gate = ints(1, *want[:, :, 0].shape).contiguous(memory_format=torch.channels_last)
            y = ffs.conv3d(x, w, b, pad=pad, stride=stride, res=r, gate=gate)
            assert torch.equal(y.float(), (want + r) * gate[:, :, None]), (shape, k, trs)


# transposed convs: N, C, (D,) H, W -> K; filter, padding, stride, output padding
DECONVS = [
    ((2, 32, 13, 17), 24, (4, 4), (1, 1), (2, 2), (0, 0)),
    ((1, 40, 9, 14), 16, (3, 3), (1, 1), (2, 2), (1, 1)),
    ((1, 24, 9, 14), 72, (3, 3), (0, 0), (2, 2), (0, 1)),
    ((2, 24, 9, 14), 9, (4, 4), (1, 1), (2, 2), (1, 0)),
    ((1, 16, 11, 10), 1, (3, 3), (1, 1), (2, 2), (0, 0)),
    ((1, 64, 7, 9), 136, (2, 2), (0, 0), (2, 2), (0, 0)),
    ((1, 48, 5, 6), 48, (8, 8), (0, 0), (8, 8), (0, 0)),
    ((2, 8, 7, 9), 12, (5, 4), (2, 3), (3, 2), (2, 1)),
    ((1, 16, 7, 9), 16, (3, 3), (2, 2), (2, 2), (0, 0)),  # as much padding as fits
    ((1, 16, 7, 9), 16, (3, 1), (1, 0), (1, 1), (0, 0)),
    ((1, 8, 7, 9), 8, (2, 2), (0, 0), (3, 3), (0, 0)),  # rows between the filters
    ((1, 16, 1, 1), 16, (3, 3), (1, 1), (2, 2), (0, 0)),  # one row, of the second phase
    ((1, 16, 30, 40), 32, (4, 4), (0, 0), (4, 4), (0, 0)),
    ((2, 32, 5, 6, 7), 16, (4, 4, 4), (1, 1, 1), (2, 2, 2), (0, 0, 0)),
    ((1, 64, 4, 6, 7), 32, (3, 3, 3), (1, 1, 1), (2, 2, 2), (1, 1, 1)),
    ((1, 16, 5, 6, 7), 8, (4, 4, 4), (1, 1, 1), (2, 2, 2), (0, 0, 0)),
    ((2, 16, 5, 6, 7), 1, (3, 3, 3), (1, 1, 1), (2, 2, 2), (1, 1, 1)),
    ((1, 24, 5, 6, 7), 12, (3, 4, 4), (1, 1, 1), (1, 2, 2), (0, 0, 0)),
    ((1, 320, 3, 4, 5), 40, (2, 2, 2), (0, 0, 0), (2, 2, 2), (0, 0, 0)),
    ((2, 16, 3, 6, 7), 8, (4, 4, 4), (0, 1, 1), (3, 2, 2), (2, 0, 0)),  # a part with one plane, more of them than x
    ((2, 16, 4, 6, 7), 8, (4, 4, 4), (3, 1, 1), (3, 2, 2), (0, 0, 0)),  # and with fewer
]


@pytest.mark.gpu
@pytest.mark.parametrize("tile", TILES)
def test_transposed_conv_tile_is_exact_on_integers(tile: int, force_tile: Callable[[int], None]) -> None:
    """All phases and paddings: plain, with all terms of the epilogue, into a slice that leaves its neighbours alone."""
    force_tile(tile)
    ints = functools.partial(_ints, torch.Generator("cuda").manual_seed(0))
    for shape, k, size, pad, stride, more in DECONVS:
        volume = len(size) == 3
        cl = torch.channels_last_3d if volume else torch.channels_last
        x, w, b = ints(2, *shape).contiguous(memory_format=cl), ints(1, shape[1], k, *size), ints(9, k)
        w = w * (torch.rand_like(w, dtype=torch.float32) < 200 / w[:, 0].numel())  # |y| < 2048
        want = (F.conv_transpose3d if volume else F.conv_transpose2d)(x.float(), w.float(), None, stride, pad, more)
        conv = Deconv(w, pad, stride, more)
        assert torch.equal(conv(x).float(), want), (shape, k, size)
        r, scale, shift = ints(9, *want.shape).contiguous(memory_format=cl), ints(1, k).float(), ints(9, k).float()
        each = (-1, *(1,) * len(size))
        at = 8 if k % 8 == 0 else 3
        y = torch.full((want.shape[0], k + 16, *want.shape[2:]), 7.0, device="cuda").half().contiguous(memory_format=cl)
        for after in (False, True):
            v = (want + b.view(each)) * scale.view(each) + shift.view(each)
            v = (v.relu() + r).relu() if after else (v + r).relu()
            conv(x, b, r, 1, scale=scale, shift=shift, after=after, out=y[:, at : at + k])
            assert torch.equal(y[:, at : at + k].float(), v), (shape, k, size, after)
        assert (torch.cat([y[:, :at], y[:, at + k :]], 1) == 7).all(), (shape, k, size)


def _slice(g: torch.Generator, top: int, n: int, c: int, *hw: int, by: int = 1) -> torch.Tensor:
    """Channels 8 ... 8 + c of a wider channels-last map, multiples of 1 / `by`."""
    return (_ints(g, top, n, c + 24, *hw) / by).contiguous(memory_format=torch.channels_last)[:, 8 : 8 + c]


@pytest.mark.gpu
@pytest.mark.parametrize("tile", TILES)
def test_second_output_and_map_are_exact_on_integers(tile: int, force_tile: Callable[[int], None]) -> None:
    """`conv_fused` into two slices, one channel of both a map, less the pixel's column."""
    force_tile(tile)
    g, cl = torch.Generator("cuda").manual_seed(0), torch.channels_last
    x, w, b = _slice(g, 2, 2, 40, 17, 30), _ints(g, 1, 72, 40, 3, 3).contiguous(memory_format=cl), _ints(g, 9, 72)
    want, flow = F.conv2d(x.float(), w.float(), b.float(), 1, 1).relu(), _ints(g, 99, 2, 17, 30).float()
    want[:, 70] = flow - torch.arange(30.0, device="cuda")
    out, copy = (torch.full((2, 88, 17, 30), 7.0, device="cuda").half().contiguous(memory_format=cl) for _ in "ab")
    put = {"out": out[:, 8:80], "copy": copy[:, 16:], "extra": (70, flow), "minus_x": True}
    conv_fused(x, w, b, None, (1, 1), (1, 1), 1, **put)
    assert torch.equal(out[:, 8:80].float(), want)
    assert torch.equal(copy[:, 16:].float(), want)
    assert (torch.cat([out[:, :8], out[:, 80:], copy[:, :16]], 1) == 7).all()


@pytest.mark.gpu
@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("full", [False, True])
def test_gru_convs_on_every_tile(tile: int, full: bool, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: FBT001
    """The gates and the new state from exact sums, every map a slice; `full`: with bias, context, blend and a copy."""
    monkeypatch.setattr("fastforks.kernels.gru_conv.tile", lambda *_a, **_k: tile)
    g, cl = torch.Generator("cuda").manual_seed(0), torch.channels_last
    lib, hw, d = gru_conv.load(torch.device("cuda")), (17, 30), 40
    x = _ints(g, 1, 2, 48, *hw).contiguous(memory_format=cl)
    wzr, wq = ((_ints(g, 1, k, 48, 3, 3) / 16).contiguous(memory_format=cl) for k in (2 * d, d))
    unit = functools.partial(torch.rand, device="cuda", generator=g)
    h, other = (_slice(g, 8, 2, d, *hw, by=8) for _ in "ho")
    z, rh, new, new2 = (_slice(g, 1, 2, d, *hw) for _ in range(4))
    ctx, cq = (_slice(g, 8, 2, c, *hw, by=8) for c in (2 * d, d))
    bzr, bq, att = unit(2 * d) - 0.5, unit(d) - 0.5, unit(2, 1, *hw).half()

    def total(w: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = F.conv2d(x.float(), w.float(), padding=1)
        return y + b.view(1, -1, 1, 1) + c if full else y

    lib.gates(x, wzr, h, z, rh, **({"bias": bzr, "ctx": ctx} if full else {}))
    zr = total(wzr, bzr, ctx).sigmoid()
    torch.testing.assert_close(z.float(), zr[:, :d], rtol=0, atol=1e-3)
    torch.testing.assert_close(rh.float(), zr[:, d:] * h, rtol=0, atol=1e-3)
    want = h + z.float() * (total(wq, bq, cq).tanh() - h)
    if full:
        want += att * (other - want)
    outs = (h, new, new2)[: 2 if full else 1]  # in place, like the GRU loops
    lib.state(x, wq, h, z, outs, **({"bias": bq, "ctx": cq, "blend": (other, att)} if full else {}))
    for y in outs:
        torch.testing.assert_close(y.float(), want, rtol=0, atol=2e-3)
