"""`fastforks.kernels.torch_resize` against PyTorch: the resizes bit for bit, the average pools to half a unit."""

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.torch_ops import ops_of, swapped

CL = torch.channels_last
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _inference():
    with torch.inference_mode():
        yield


@pytest.fixture
def ours(monkeypatch: pytest.MonkeyPatch):
    """`torch_resize`, whose drop-ins may not hand a call to PyTorch, also none that it ends as soon."""
    from fastforks.kernels import torch_resize  # noqa: PLC0415

    def torchs(*_: object) -> None:
        pytest.fail("PyTorch's function")

    for name in ("_torch_interpolate", "_torch_adaptive_avg_pool2d", "_torch_avg_pool2d"):
        monkeypatch.setattr(torch_resize, name, torchs)
    plans = (torch_resize._taken, torch_resize._aa_faster, torch_resize._aa_plan)
    for f in plans:
        f.cache_clear()
    monkeypatch.setattr(torch_resize, "_SHORT", -1)
    monkeypatch.setattr(torch_resize, "_QUICK", 0)
    yield torch_resize
    for f in plans:
        f.cache_clear()


def _maps(*shape: int) -> list[torch.Tensor]:
    """A random map in both types and as NCHW, channels-last and the last channels of a wider channels-last map."""
    n, c, h, w = shape
    g = torch.Generator("cuda").manual_seed(c)
    x = torch.randn(n, c + 8, h, w, device="cuda", generator=g)
    wide = x.contiguous(memory_format=CL)
    return [
        v.to(t)
        for t in (torch.float16, torch.float32)
        for v in (x[:, :c], wide[:, :c].contiguous(memory_format=CL), wide[:, 8:])
    ]


SHAPES = [(1, 64, 37, 53), (2, 19, 24, 31), (1, 3, 40, 30), (1, 1, 65, 33), (3, 8, 5, 7)]
TO = [{"size": (80, 97)}, {"size": (17, 1)}, {"scale_factor": 2}, {"scale_factor": (0.5, 1.7)}]
TO += [{"scale_factor": (1.01, 1.3)}, {"scale_factor": 1.3, "recompute_scale_factor": True}]  # one side unchanged
MODES = [("bilinear", None), ("bilinear", True), ("bicubic", None), ("bicubic", True), ("nearest", None)]
MODES += [("nearest-exact", None)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("mode", "align_corners"), MODES)
def test_interpolate_has_pytorchs_bits(ours, shape: tuple[int, ...], mode: str, align_corners: bool | None) -> None:  # noqa: FBT001
    for x in _maps(*shape):
        for to in (*TO, {"size": shape[2:]}):
            want = F.interpolate(x, **to, mode=mode, align_corners=align_corners)
            got = ours.interpolate(x, **to, mode=mode, align_corners=align_corners)
            assert got.dtype == want.dtype
            assert torch.equal(got, want), (x.dtype, x.stride(), to)
            assert got.is_contiguous(memory_format=CL) == want.is_contiguous(memory_format=CL)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("mode", "taps"), [("bilinear", 0), ("bicubic", 0), ("bicubic", 1e9)])
def test_antialiased_has_pytorchs_bits(ours, monkeypatch, shape: tuple[int, ...], mode: str, taps: float) -> None:
    """In one launch and, bicubic from `taps` on, with the rows' sums in a launch before."""
    monkeypatch.setattr(ours, "_TAPS", taps)
    for x in _maps(*shape):
        for size in ((80, 97), (17, 11), (5, 60)):
            want = F.interpolate(x, size, mode=mode, antialias=True)
            assert torch.equal(ours.interpolate(x, size, mode=mode, antialias=True), want), (x.dtype, x.stride(), size)


WINDOWS = [(2,), (3, 2, 1), (3, 2, 1, False, False), ((3, 5), (1, 2)), (8,)]


@pytest.mark.parametrize("shape", [(1, 64, 37, 53), (2, 24, 32, 48), (1, 3, 40, 30), (3, 256, 12, 15)])
def test_pools_are_within_half_a_unit(ours, shape: tuple[int, ...]) -> None:
    """float16 results are the float32 sums' averages, rounded once (PyTorch's adaptive pool: up to 0.94 units)."""
    for m in _maps(*shape):
        form = CL if m.stride(1) == 1 else torch.contiguous_format
        x = (m + 1).contiguous(memory_format=form)  # no sums near 0, whose unit is far below the inputs'
        unit = torch.finfo(x.dtype).eps * (0.51 if x.dtype == torch.float16 else 16)
        d = x.double()
        pairs = [(ours.adaptive_avg_pool2d(x, s, every=True), F.adaptive_avg_pool2d(d, s)) for s in (2, (3, 6))]
        pairs += [(ours.avg_pool2d(x, *w, every=True), F.avg_pool2d(d, *w)) for w in WINDOWS]
        if shape[0] == 1 and form == CL and shape[2] * shape[3] <= 1200:
            pairs.append((ours.adaptive_avg_pool2d(x, 1, every=True), d.mean((2, 3), keepdim=True)))
        for got, want in pairs:
            assert got.dtype == x.dtype
            assert bool(((got - want).abs() <= unit * 2 ** want.abs().clamp_min(0.25).log2().floor()).all()), want.shape
            assert got.is_contiguous(memory_format=form)


@pytest.mark.parametrize(
    ("skip", "x"),
    [
        ((1, 64, 144, 256), (1, 128, 72, 128)),  # ViTMatte's x2 fusion stage
        ((2, 16, 37, 53), (2, 24, 19, 27)),  # odd sizes, batch 2
        ((1, 8, 10, 12), (1, 8, 10, 12)),  # same size: a copy
        ((1, 6, 20, 24), (1, 8, 10, 12)),  # skip channels % 8 != 0: a concatenation
    ],
)
def test_cat_resized(skip: tuple[int, ...], x: tuple[int, ...]) -> None:
    """`cat_resized` equals `cat([skip, interpolate(x, skip's size)])` bit for bit, channels-last."""
    from fastforks.kernels import torch_resize  # noqa: PLC0415

    s, y = (torch.randn(v, device="cuda").half().contiguous(memory_format=CL) for v in (skip, x))
    ref = torch.cat([s, F.interpolate(y, skip[-2:], mode="bilinear", align_corners=False)], 1)
    out = torch_resize.cat_resized(s, y)
    assert out.is_contiguous(memory_format=CL)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(("c", "at"), [(16, 8), (8, 4), (6, 3), (1, 0)])  # vectors, a pixel off them, single values
def test_resize_into(c: int, at: int, dtype: torch.dtype) -> None:
    """Writes `interpolate`'s bits into channels of a wider map and leaves the other channels alone."""
    from fastforks.kernels import torch_resize  # noqa: PLC0415

    x = torch.randn(2, c, 19, 27, device="cuda", dtype=dtype).contiguous(memory_format=CL)
    for size in ((37, 53), (19, 27), (9, 60)):  # the second: a copy
        for ac in (False, True):
            out = torch.empty((2, c + 16, *size), device="cuda", dtype=dtype, memory_format=CL).fill_(7)
            torch_resize.resize_into(out[:, at : at + c], x, align_corners=ac)
            assert torch.equal(out[:, at : at + c], F.interpolate(x, size, mode="bilinear", align_corners=ac))
            assert (out[:, :at] == 7).all()
            assert (out[:, at + c :] == 7).all()


def test_other_calls_are_pytorchs() -> None:
    """Types, modes, sizes and errors that the kernels do not take; autocast and the caller's autograd."""
    ops = ops_of(["torch_resize"], every=True)
    x = torch.randn(1, 4, 9, 11, device="cuda")
    calls = [
        lambda: F.interpolate(x, (4, 200), mode="bicubic"),
        lambda: F.interpolate(x, (4, 5), mode="bilinear", recompute_scale_factor=True),
        lambda: F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True),
        lambda: F.interpolate(x[0], 5),
        lambda: F.interpolate(x[None], (2, 3, 4), mode="trilinear"),
        lambda: F.interpolate(x.cpu(), (4, 5), mode="bilinear"),
        lambda: F.interpolate((x * 9).to(torch.uint8), (4, 5)),
        lambda: F.interpolate(x, (4, 5), mode="area"),
        lambda: F.interpolate(x[:, :, :0], (4, 5)),
        lambda: F.interpolate(x, (0, 5)),
        lambda: F.interpolate(x, (4, 5), 2.0),
        lambda: F.interpolate(x, (4, 5, 6)),
        lambda: F.interpolate(x, (4, 5), align_corners=True),
        lambda: F.adaptive_avg_pool2d(x, (None, 3)),
        lambda: F.adaptive_avg_pool2d(x[0], 2),
        lambda: F.adaptive_avg_pool2d(x.double(), 2),
        lambda: F.avg_pool2d(x, 2, ceil_mode=True),
        lambda: F.avg_pool2d(x[:, :, 1:, 1:], 2, ceil_mode=True),
        lambda: F.avg_pool2d(x, 2, divisor_override=3),
        lambda: F.avg_pool2d(x, 2, stride=[]),
        lambda: F.avg_pool2d(x, 3, padding=2),
        lambda: F.avg_pool2d(x, 20),
    ]

    def outcome(call) -> tuple[torch.Tensor | None, str]:
        try:
            return call(), ""
        except (RuntimeError, ValueError, TypeError) as e:
            return None, f"{type(e).__name__}: {e}"

    for i, call in enumerate(calls):
        want, error = outcome(call)
        with swapped(ops):
            got, message = outcome(call)
        assert message == error, i
        if want is not None:
            torch.testing.assert_close(got, want, msg=lambda m, i=i: f"{i}: {m}")
    half = x.half()
    for f in (F.interpolate, F.avg_pool2d, lambda v, s: F.interpolate(v, scale_factor=1 / s, mode="area")):
        with torch.autocast("cuda", torch.float16):
            want = f(half, 2)
            with swapped(ops):
                got = f(half, 2)
        assert got.dtype == want.dtype
        torch.testing.assert_close(got, want)
    with torch.inference_mode(mode=False), swapped(ops):
        leaf = torch.ones(1, 1, 4, 4, device="cuda", requires_grad=True)
        F.interpolate(leaf, 8).sum().backward()
        assert torch.equal(leaf.grad, torch.full_like(leaf, 4))


def test_replay_computes_what_eager_calls_do() -> None:
    """Also with weight tables that are built inside the capture and dropped from the cache before the replay."""
    from fastforks.kernels import torch_resize  # noqa: PLC0415

    def net(x: torch.Tensor) -> list[torch.Tensor]:
        y = [F.interpolate(x, (61, 47), mode=m, antialias=True) for m in ("bilinear", "bicubic")]
        y += [F.interpolate(x, scale_factor=2, mode=m) for m in ("bilinear", "nearest")]
        return [*y, F.avg_pool2d(x, 3, 2, 1), F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool2d(x, (3, 2))]

    x = torch.randn(1, 24, 30, 41, device="cuda").half().contiguous(memory_format=CL)
    with swapped(ops_of(["torch_resize"], every=True)):
        want = net(x)
        torch_resize._stream_tables.cache_clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = net(x)
        torch_resize._stream_tables.cache_clear()
        filler = [torch.full((99, 99), float("nan"), device="cuda") for _ in range(32)]
        for y in got:
            y.zero_()
        graph.replay()
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True)), len(filler)
