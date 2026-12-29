"""cudnn_hacc: the fused conv where it fits, else a cuDNN plan per geometry, built on its first call."""

from __future__ import annotations

import gc
import time
import weakref
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core import kernels
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc
from fastforks.shared import cnn_kernels
from fastforks.shared.cuda_graphs import GraphCache

pytestmark = pytest.mark.gpu

CL = torch.channels_last


FITS_FUSED = cudnn_hacc.fits_fused


@pytest.fixture
def conv(monkeypatch: pytest.MonkeyPatch) -> cudnn_hacc.CudnnHalfConv:
    """cuDNN for every geometry, never the fused conv."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if torch.version.hip:
        pytest.skip("AMD GPUs have no cuDNN")
    monkeypatch.setattr(cudnn_hacc, "fits_fused", lambda *_: False)
    cudnn_hacc.load(torch.device("cuda"))
    assert cudnn_hacc._works(torch.device("cuda", 0))
    return cudnn_hacc.CudnnHalfConv()  # own plan cache


def _xw(h: int, w: int, c: int = 32, k: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator("cuda").manual_seed(h * 1000 + w)
    x = torch.randn(1, c, h, w, device="cuda", generator=g).half().contiguous(memory_format=CL)
    wt = (0.1 * torch.randn(c, c, k, k, device="cuda", generator=g)).half().contiguous(memory_format=CL)
    return x, wt


def test_first_call_builds_the_plan(conv: cudnn_hacc.CudnnHalfConv) -> None:
    """The first call of a geometry already runs its plan: every call gives the same output, one in a graph too."""
    x, w = _xw(44, 52)
    y1 = conv.conv(x, w, None, [1, 1], [1, 1])
    assert len(conv._plans) == 1
    torch.testing.assert_close(y1, F.conv2d(x, w, None, 1, 1), rtol=0, atol=0.05)  # fp16 accumulation
    assert torch.equal(conv.conv(x, w, None, [1, 1], [1, 1]), y1)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph, fresh = torch.cuda.CUDAGraph(), cudnn_hacc.CudnnHalfConv()
    assert fresh.handle  # cuDNN itself cannot start inside a capture
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        y = fresh.conv(x, w, None, [1, 1], [1, 1])
    graph.replay()
    torch.cuda.current_stream().wait_stream(side)
    assert torch.equal(y, y1)


def test_captured_workspace_is_the_graphs(conv: cudnn_hacc.CudnnHalfConv) -> None:
    """A graph keeps its own workspace: memory allocated after the capture is not written by a replay.

    A graph holding a workspace freed later wrote into reused memory (ETH3D size streams: illegal address on replay).
    """
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(1, 60, 112, 184, device="cuda", generator=g).half().contiguous(memory_format=CL)
    w = (0.1 * torch.randn(9, 60, 3, 3, device="cuda", generator=g)).half().contiguous(memory_format=CL)
    conv.conv(x, w, None, [1, 1], [1, 1])  # channels off the multiple of 8: a plan with a workspace
    e = next(iter(conv._plans.values()))
    if not isinstance(e, cudnn_hacc._Plan) or not e.workspace:
        pytest.skip("no plan with a workspace")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        conv.conv(x, w, None, [1, 1], [1, 1])  # eager warm-up
        with torch.cuda.graph(graph, stream=side):
            y = conv.conv(x, w, None, [1, 1], [1, 1])
        junk = torch.full((e.workspace,), 7, device="cuda", dtype=torch.uint8)  # may reuse the freed block
        graph.replay()
    torch.cuda.current_stream().wait_stream(side)
    assert bool((junk == 7).all())
    torch.testing.assert_close(y, conv.conv(x, w, None, [1, 1], [1, 1]), rtol=0, atol=0)


def _geometry(
    pad: tuple[int, ...],
    stride: tuple[int, ...],
    dil: tuple[int, ...] | None = None,
) -> cudnn_hacc._Geometry:
    return cudnn_hacc._Geometry(pad, stride, dil or (1,) * len(pad))


@pytest.mark.parametrize(
    ("x", "w", "g"),
    [
        ((1, 32, 60, 80), (32, 32, 3, 3), _geometry((1, 1), (1, 1))),
        ((1, 64, 61, 77), (128, 64, 3, 3), _geometry((1, 1), (2, 2))),
        ((1, 3, 60, 80), (32, 3, 3, 3), _geometry((1, 1), (1, 1))),  # the first config needs runtime compilation
        ((1, 64, 40, 64), (64, 64, 1, 1), _geometry((0, 0), (1, 1))),
        ((1, 8, 12, 30, 40), (16, 8, 3, 3, 3), _geometry((1, 1, 1), (1, 1, 1))),
    ],
)
def test_first_configs_give_the_full_list_plan(
    conv: cudnn_hacc.CudnnHalfConv, x: tuple[int, ...], w: tuple[int, ...], g: cudnn_hacc._Geometry
) -> None:
    """Fetching only the first heuristic configs picks the plan fetching all of them would; output ~ torch."""
    mf = CL if len(x) == 4 else torch.channels_last_3d
    rng = torch.Generator("cuda").manual_seed(0)
    wt = (0.1 * torch.randn(w, device="cuda", generator=rng)).half().contiguous(memory_format=mf)
    xt = torch.randn(x, device="cuda", generator=rng).half().contiguous(memory_format=mf)
    e = conv._build(xt, wt, g)
    assert e is not None
    y = torch.empty(e.out_shape, device="cuda", dtype=torch.half, memory_format=mf)
    conv._execute(e, xt, wt, y)
    want = cudnn_hacc._torch_conv(xt.float(), wt.float(), None, g)
    torch.testing.assert_close(y.float(), want, rtol=0, atol=0.02 * float(want.abs().max()))
    tensors = ((list(t.shape), list(t.stride())) for t in (xt, wt, y))
    graph = cudnn_hacc._backend.op_graph(conv.handle, *tensors, **_attributes(g))
    assert next(conv._usable(graph, e.out_shape, cudnn_hacc._backend.HEUR_A, None)).name == e.name


def _attributes(g: cudnn_hacc._Geometry) -> dict[str, Any]:
    fp32 = cudnn_hacc._fp32(torch.device("cuda"))
    return {"padding": g[0], "stride": g[1], "dilation": g[2], "fp32": fp32}


def test_skipped_engines(conv: cudnn_hacc.CudnnHalfConv, monkeypatch: pytest.MonkeyPatch) -> None:
    """A first config that is not usable (here: a skipped engine) makes the query go on to the next ones."""
    x, w = _xw(36, 52)
    g = _geometry((1, 1), (1, 1))
    first = conv._build(x, w, g)
    assert first is not None
    monkeypatch.setattr(cudnn_hacc, "_SKIP_ENGINES", (*cudnn_hacc._SKIP_ENGINES, first.engine))
    other = conv._build(x, w, g)
    assert other is not None
    assert other.engine != first.engine


@pytest.mark.parametrize(
    ("x", "k", "pad", "stride", "dil"),
    [
        ((1, 64, 61, 77), 64, (2, 2), (1, 1), (2, 2)),
        ((2, 32, 33, 45), 48, (4, 4), (1, 1), (4, 4)),
        ((1, 64, 97, 129), 64, (4, 4), (1, 1), (4, 4)),
        ((1, 32, 31, 37), 32, (0, 1), (2, 1), (2, 4)),
        ((1, 8, 9, 21, 23), 16, (2, 2, 2), (1, 1, 1), (2, 2, 2)),
    ],
)
def test_dilated_conv_matches_torch(  # noqa: PLR0913, PLR0917 - one geometry per case
    conv: cudnn_hacc.CudnnHalfConv,
    x: tuple[int, ...],
    k: int,
    pad: tuple[int, ...],
    stride: tuple[int, ...],
    dil: tuple[int, ...],
) -> None:
    """Dilated 3x3(x3) convs (mmseg ResNet-d8: dilation 2 / 4) ~ torch, on a cuDNN plan."""
    nd = len(x) - 2
    mf = CL if nd == 2 else torch.channels_last_3d
    g = torch.Generator("cuda").manual_seed(1)
    xt = torch.randn(x, device="cuda", generator=g).half().contiguous(memory_format=mf)
    wt = (0.1 * torch.randn((k, x[1], *[3] * nd), device="cuda", generator=g)).half().contiguous(memory_format=mf)
    b = torch.randn(k, device="cuda", generator=g).half()
    ref = F.conv2d if nd == 2 else F.conv3d
    want = ref(xt.float(), wt.float(), b.float(), stride, pad, dil)
    kernels.reset_fallbacks()
    y = conv.conv(xt, wt, b, pad, stride, dil)
    assert y.shape == want.shape
    torch.testing.assert_close(y.float(), want, rtol=0, atol=0.02 * float(want.abs().max()))
    assert len(conv._plans) == 1
    assert isinstance(next(iter(conv._plans.values())), cudnn_hacc._Plan)  # cuDNN ran it, not the torch fallback
    assert kernels.fallbacks() == {}


@pytest.mark.parametrize("fused", [False, True])
def test_misaligned_input(conv: cudnn_hacc.CudnnHalfConv, fused: bool, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: FBT001
    """A packed input off the 16-byte alignment (cuDNN raises on it) gives the aligned input's result."""
    if fused:
        monkeypatch.setattr(cudnn_hacc, "fits_fused", FITS_FUSED)
    x, w = _xw(40, 56)
    flat = torch.empty(x.numel() + 1, device="cuda", dtype=torch.float16)
    moved = flat[1:].view(1, 40, 56, 32).permute(0, 3, 1, 2).copy_(x)
    assert moved.data_ptr() % 16
    for run in (
        lambda x: conv.conv(x, w, None, [1, 1], [1, 1]),
        lambda x: conv.conv(x, w, None, [2, 2], [1, 1], [2, 2], act=1),
        conv_ops.Deconv(w, [1, 1], [2, 2]),
    ):
        assert torch.equal(run(moved), run(x))


@pytest.mark.parametrize("fused_wins", [False, True])
def test_old_cudnn_races_the_fused_conv(
    conv: cudnn_hacc.CudnnHalfConv,
    fused_wins: bool,  # noqa: FBT001 - a parametrized case
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cuDNN before 9.10: the first call times our fused conv against it, later calls take the faster one."""
    conv._tune_all = True
    monkeypatch.setattr(cudnn_hacc, "fits_fused", FITS_FUSED)
    ops, runs = cudnn_hacc.conv_ops(), []
    fused, epilogue = ops.conv_fused, ops.epilogue

    def slowed(name: str, fn: Any, late: bool) -> Any:  # noqa: FBT001 - a wrapper
        def run(*args: Any, **kwargs: Any) -> torch.Tensor:
            runs.append(name)
            y = fn(*args, **kwargs)
            for _ in range(200 if late else 0):  # GPU work the race's events see
                y = y.clone()
            return y

        return run

    monkeypatch.setattr(ops, "conv_fused", slowed("fused", fused, not fused_wins))
    monkeypatch.setattr(ops, "epilogue", slowed("cudnn", epilogue, fused_wins))
    x, w = torch.randn(1, 32, 24, 32, device="cuda").half(), torch.randn(64, 32, 3, 3, device="cuda").half() / 17
    b = torch.randn(64, device="cuda").half()
    want = F.conv2d(x.float(), w.float(), b.float(), padding=1).relu()
    for _ in range(3):
        torch.testing.assert_close(conv.conv(x, w, b, (1, 1), (1, 1), act=1).float(), want, rtol=0, atol=0.02)
    raced = 2 * (1 + cudnn_hacc.TUNE_REPS)
    assert runs[:raced] == ["fused", "cudnn"] * (raced // 2)
    assert runs[raced:] == ["fused" if fused_wins else "cudnn"] * 3
    slope = conv.conv(x, w, b, (1, 1), (1, 1), act=cudnn_hacc.conv_ops().SLOPE, affine=(0.1, 0.0))
    want = F.leaky_relu(F.conv2d(x.float(), w.float(), b.float(), padding=1), 0.1)
    torch.testing.assert_close(slope.float(), want, rtol=0, atol=0.02)


@pytest.mark.parametrize("torch_wins", [False, True])
def test_old_cudnn_keeps_the_fastest(
    conv: cudnn_hacc.CudnnHalfConv,
    torch_wins: bool,  # noqa: FBT001 - a parametrized case
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cuDNN before 9.10: a geometry's first call times all plans and torch's conv and keeps the fastest (None:
    torch's); a deep volume is timed on a slab. All of it ~ torch, also into a channel slice."""
    conv._tune_all = True
    torch_conv, raced = cudnn_hacc._torch_conv, []

    def late(x: torch.Tensor, *args: Any) -> torch.Tensor:
        raced.append(x.shape[2])
        time.sleep(0.02)  # the race's events see it
        return torch_conv(x, *args)

    monkeypatch.setattr(cudnn_hacc, "_torch_conv", late)
    if torch_wins:
        monkeypatch.setattr(cudnn_hacc, "TUNE_SLACK", 0.0)  # no plan is that fast
    buf = torch.zeros(1, 40, 24, 32, device="cuda", dtype=torch.float16)
    dest = buf[..., 8:24].permute(0, 3, 1, 2)
    one = (1, 1)
    for nd, run, ref in (
        (2, lambda x, w: conv.conv(x, w, None, one, one), lambda x, w: F.conv2d(x, w, padding=1)),
        (2, lambda x, w: conv.conv(x, w, None, one, one, out=dest), lambda x, w: F.conv2d(x, w, padding=1)),
        (3, lambda x, w: conv.conv(x, w, None, (*one, 1), (*one, 1)), lambda x, w: F.conv3d(x, w, padding=1)),
    ):
        mf = CL if nd == 2 else torch.channels_last_3d
        x = torch.randn(1, 16, 40, *[24] * (nd - 1), device="cuda").half().contiguous(memory_format=mf)
        w = (0.1 * torch.randn(16, 16, *[3] * nd, device="cuda")).half().contiguous(memory_format=mf)
        want = ref(x.float(), w.float())
        raced.clear()
        conv._plans.clear()
        for _ in range(2):
            torch.testing.assert_close(run(x, w).float(), want, rtol=0, atol=0.02 * float(want.abs().max()))
        assert (list(conv._plans.values())[-1] is None) is torch_wins
        if not torch_wins:
            assert raced == [40 if nd == 2 else cudnn_hacc.TUNE_DEPTH] * (1 + cudnn_hacc.TUNE_REPS)
    assert not buf[..., :8].any()
    assert not buf[..., 24:].any()


def test_old_cudnn_times_the_likely_plans_of_a_large_conv(
    conv: cudnn_hacc.CudnnHalfConv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All plans run once on the first rows of one image, the fastest and those not listed for so few rows in full."""
    conv._tune_all = True
    execute, runs = conv._execute, []

    def run(e: Any, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
        runs.append((x.shape[0], x.shape[2], e.name))
        execute(e, x, w, y)

    monkeypatch.setattr(conv, "_execute", run)
    x = torch.randn(2, 16, 400, 48, device="cuda").half().contiguous(memory_format=CL)
    w = (0.1 * torch.randn(16, 16, 3, 3, device="cuda")).half().contiguous(memory_format=CL)
    want = F.conv2d(x.float(), w.float(), padding=1)
    names = {}
    for macs in (cudnn_hacc.TUNE_MACS, 1.0):
        monkeypatch.setattr(cudnn_hacc, "TUNE_MACS", macs)
        runs.clear()
        conv._plans.clear()
        y = conv._run(x, w, cudnn_hacc._Geometry((1, 1), (1, 1), (1, 1)))
        if y is not None:  # else torch's conv is the fastest
            torch.testing.assert_close(y.float(), want, rtol=0, atol=0.02 * float(want.abs().max()))
        names[macs] = {name for *shape, name in runs if shape == [2, 400]}
    part = [name for *shape, name in runs if shape == [1, 56]]
    every, likely = names.values()
    assert len(part) == len(set(part))
    assert set(part) <= every
    assert likely <= every
    assert every - set(part) <= likely
    assert len(likely & set(part)) == min(cudnn_hacc.TUNE_TOP, len(part))


@pytest.mark.parametrize(
    ("x", "w", "pad", "stride", "dil"),
    [
        ((1, 32, 20, 20), (32, 16, 3, 3), (1, 1), (1, 1), (1, 1)),  # groups 2
        ((1, 32, 20, 20), (32, 32, 3, 3), (1,), (1, 1), (1, 1)),  # padding rank
        ((1, 32, 20, 20), (32, 32, 3, 3), (1, 1), (0, 1), (1, 1)),  # stride 0
        ((1, 32, 20, 20), (32, 32, 3, 3), (1, 1), (1, 1), (0, 1)),  # dilation 0
        ((1, 32, 6, 6), (32, 32, 3, 3), (0, 0), (1, 1), (4, 4)),  # empty output
    ],
)
def test_unsupported_geometry_raises(  # noqa: PLR0913, PLR0917 - one geometry per case
    conv: cudnn_hacc.CudnnHalfConv,
    x: tuple[int, ...],
    w: tuple[int, ...],
    pad: tuple[int, ...],
    stride: tuple[int, ...],
    dil: tuple[int, ...],
) -> None:
    xt = torch.randn(x, device="cuda").half().contiguous(memory_format=CL)
    wt = torch.randn(w, device="cuda").half().contiguous(memory_format=CL)
    with pytest.raises(ValueError, match="unsupported geometry"):
        conv._build(xt, wt, _geometry(pad, stride, dil))


@pytest.mark.skipif(torch.version.hip is not None, reason="AMD GPUs have no cuDNN")
def test_plan_outlives_its_instance() -> None:
    """A plan keeps its cuDNN handle alive; the handle is destroyed (`cudnnDestroy`) once nothing uses it."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x, w = _xw(16, 24)
    conv = cudnn_hacc.CudnnHalfConv()
    handle = weakref.ref(conv.handle)
    e = conv._build(x, w, _geometry((1, 1), (1, 1)))
    assert e is not None
    del conv
    gc.collect()
    assert handle() is not None  # held by the plan
    del e
    gc.collect()
    assert handle() is None


@pytest.mark.usefixtures("graph_lifecycle")
def test_graph_cache_capture_after() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cache = GraphCache(lambda x: x * 2, capture_after=3)
    x = torch.ones(4, device="cuda")
    for _ in range(3):
        assert cache.run("k", x) is None  # eager
    assert not cache.graphs
    torch.testing.assert_close(cache.run("k", x), x * 2)  # 4th call: captured
    assert len(cache.graphs) == 1
    assert GraphCache(lambda x: x, capture_after=0)._capture_after == 1  # one-off shapes never capture


def test_torch_runs_the_convs_when_cudnn_plans_do_not_work(
    conv: cudnn_hacc.CudnnHalfConv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    x, w = _xw(16, 24)

    def broken(*_: object) -> list[object]:
        raise cudnn_hacc._backend.CudnnError

    monkeypatch.setattr(cudnn_hacc._backend, "heuristics", broken)
    cudnn_hacc._works.cache_clear()
    try:
        y = conv.conv(x, w, None, (1, 1), (1, 1))
    finally:
        cudnn_hacc._works.cache_clear()
        kernels.reset_fallbacks()
    torch.testing.assert_close(y, torch.nn.functional.conv2d(x, w, padding=1), rtol=0, atol=1e-2)
    assert "does not work on sm_" in caplog.text


def test_no_workspace_stays_resident() -> None:
    """A kernels model holds no plan workspace between calls: it goes back to the allocator with the model."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks import stereo  # noqa: PLC0415

    cudnn_hacc.load(torch.device("cuda"))
    gc.collect()
    torch.cuda.empty_cache()
    torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")  # cuBLAS's own workspace (torch's 1x1 convs)
    base = torch.cuda.memory_allocated()
    a = stereo.load("las2-s@1", mode="kernels", device="cuda")
    a(*(torch.rand(1, 3, 384, 640, device="cuda") for _ in range(2)))
    del a
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() - base < 8 * 2**20


def test_route_convs_runs_the_plain_convs_as_module_conv(conv: cudnn_hacc.CudnnHalfConv) -> None:
    """`route_convs` overrides the dense fp16 convs with `module_conv`, bit-identical to the direct `conv_half_acc` call
    (fp32 input cast to fp16), and leaves these alone."""
    del conv  # the CUDA skip + self-test
    torch.manual_seed(0)
    plain, strided = torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.Conv2d(32, 32, 3, stride=2, padding=(1, 0))
    skipped = [
        torch.nn.Conv2d(32, 32, 3, padding="same"),
        torch.nn.Conv2d(32, 32, 3, padding=1, groups=2),
        torch.nn.Conv2d(32, 32, 3, padding=1, padding_mode="circular"),
    ]
    net = torch.nn.Sequential(plain, strided, *skipped).cuda().half()
    assert cudnn_hacc.route_convs(net.modules()) == 2
    assert all(type(m) is torch.nn.Conv2d for m in skipped)
    assert all(type(m) is not torch.nn.Conv2d for m in (plain, strided))
    x = torch.randn(1, 16, 37, 41, device="cuda")
    with torch.inference_mode():
        for m in (plain, strided):
            want = cudnn_hacc.conv_half_acc(x.half(), m.weight, m.bias, list(m.padding), list(m.stride))
            assert torch.equal(m(x), want)
            assert m.weight.is_contiguous(memory_format=CL)
            x = want.float()


def test_padded_convs_keep_one_copy(conv: cudnn_hacc.CudnnHalfConv, monkeypatch: pytest.MonkeyPatch) -> None:
    """The weights become a view of the padded ones, and the next conv reads the padded output without a copy."""
    del conv
    monkeypatch.setattr(cudnn_hacc._instance(), "_tune_all", False)  # JetPack's cuDNN would race both
    m = torch.nn.Conv2d(16, 12, 5, padding=2).cuda().half()
    w = m.weight.detach().clone()
    with torch.inference_mode():
        y = cudnn_hacc.module_conv(m, torch.randn(1, 16, 20, 24, device="cuda"))
    assert y.shape[1] == 12
    assert cudnn_hacc.pad8(y).shape[1] == 16
    assert cudnn_hacc.pad8(y).data_ptr() == y.data_ptr()
    assert torch.equal(m.weight, w)
    assert m.weight.untyped_storage().nbytes() == 2 * 16 * 16 * 5 * 5


def test_cat_pads_as_it_joins() -> None:
    """A padded conv after it needs no copy: its input has the zeros."""
    parts = [torch.randn(2, c, 20, 24, device="cuda") for c in (16, 3, 2)]
    parts[0] = parts[0].contiguous(memory_format=torch.channels_last)  # float32 as the others: no copy of whole words
    y = cudnn_hacc.cat(parts)
    assert torch.equal(y, torch.cat(parts, 1).half())
    wide = cudnn_hacc.pad8(y)
    assert wide.data_ptr() == y.data_ptr()
    assert not wide[:, 21:].any()
    m = torch.nn.Conv2d(21, 64, 3, padding=1, bias=False).cuda().half()
    with torch.inference_mode():
        want = F.conv2d(y.float(), m.weight.float(), padding=1)
        torch.testing.assert_close(cudnn_hacc.module_conv(m, y).float(), want, rtol=0, atol=1e-2)


@pytest.mark.parametrize("k", [12, 16])  # padded, packed
def test_weights_move_only_on_the_first_call(k: int) -> None:
    """A captured graph reads them where they were."""
    m = torch.nn.Conv2d(16, k, 3, padding=1).cuda().half()
    x = torch.randn(1, 16, 20, 24, device="cuda")
    with torch.inference_mode():
        want = F.conv2d(x, m.weight.float(), m.bias.float(), padding=1)
        places = [(cudnn_hacc.module_conv(m, x), m.weight.data_ptr())[1] for _ in range(3)]
        assert len(set(places)) == 1
        torch.testing.assert_close(cudnn_hacc.module_conv(m, x).float(), want, rtol=0, atol=1e-2)


@pytest.mark.parametrize("mode", ["reflect", "replicate"])
def test_route_convs_pads_the_border(conv: cudnn_hacc.CudnnHalfConv, mode: str) -> None:
    """The border modes: PyTorch's padding bit for bit, its conv up to the rounding of the sums."""
    del conv
    x = torch.randn(2, 16, 13, 9, device="cuda").half()
    assert torch.equal(cudnn_hacc._bordered(x, (3, 1), mode), F.pad(x, (1, 1, 3, 3), mode=mode))
    m = torch.nn.Conv2d(16, 32, (7, 3), padding=(3, 1), padding_mode=mode).cuda()
    want = m(x.float())
    assert cudnn_hacc.route_convs([m.half()]) == 1
    torch.testing.assert_close(m(x).float(), want, rtol=0, atol=0.01)


@pytest.mark.parametrize("mode", ["zeros", "reflect"])
def test_route_convs_runs_a_depthwise_conv_with_its_activation(mode: str) -> None:
    """One `dw_conv` pass; the weight stays readable, as a view of the taps the kernel reads."""
    torch.manual_seed(0)
    conv = nn.Conv2d(36, 36, (5, 3), 2, (2, 1), groups=36, padding_mode=mode)
    net, x = nn.Sequential(conv, nn.Identity(), nn.GELU()).cuda(), torch.randn(2, 36, 33, 40, device="cuda")
    want, weight = net(x.half().float()), conv.weight.half()
    assert cudnn_hacc.route_convs(net.half().modules()) == 1
    assert torch.equal(conv.weight, weight)
    assert conv.weight.data_ptr() == conv._taps.data_ptr()
    torch.testing.assert_close(net(x).float(), want, rtol=0, atol=2e-3)
    assert cudnn_hacc.route_convs([nn.Conv2d(6, 6, 3, groups=6).half()]) == 0  # no multiple of 4 channels


class ResidualConvUnit(torch.nn.Module):
    """The DPT decoders' unit."""

    def __init__(self, act: torch.nn.Module) -> None:
        super().__init__()
        self.conv1, self.conv2 = (torch.nn.Conv2d(64, 64, 3, padding=1) for _ in range(2))
        self.activation = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.activation(self.conv1(self.activation(x)))) + x


def test_act_code_knows_the_two_leaky_slopes() -> None:
    """The kernels' LeakyReLU has slope 0.2 or 0.01. Any other slope is no code: it stays a pass of its own."""
    codes = [cudnn_hacc.act_code(torch.nn.LeakyReLU(slope)) for slope in (0.2, 0.01, 0.1)]
    assert codes == [conv_ops.LEAKY, conv_ops.LEAKY_001, 0]


@pytest.mark.parametrize(
    "fn",
    [nn.ReLU(), nn.ReLU6(), nn.SiLU(), nn.Hardswish(), nn.GELU(), nn.LeakyReLU(0.2), nn.LeakyReLU(), nn.Sigmoid()],
    ids=str,
)
def test_route_convs_runs_activation_and_residual_with_the_conv(fn: nn.Module, monkeypatch: pytest.MonkeyPatch) -> None:
    """A conv (dilated too) with its activation or residual is one fused pass, no cuDNN plan; where that is slow it is
    cuDNN's conv and separate passes. Both are the float32 module within fp16 rounding."""
    torch.manual_seed(0)
    first = torch.nn.Conv2d(32, 64, 3, padding=2, dilation=2)
    net = torch.nn.Sequential(first, fn, ResidualConvUnit(fn), torch.nn.Identity(), fn)
    x = 3 * torch.randn(1, 32, 48, 48, device="cuda").half()
    want = net.cuda()(x.float())
    cudnn_hacc.route_convs(net.half().modules())
    monkeypatch.setattr(cudnn_hacc, "_TUNE_ALL_BELOW", 0)  # JetPack's cuDNN would race both
    for fused, plans in ((FITS_FUSED, 0), (lambda *_: False, 0 if torch.version.hip else 2)):  # AMD: PyTorch's conv
        conv = cudnn_hacc.CudnnHalfConv()
        monkeypatch.setattr(cudnn_hacc, "_instance", lambda conv=conv: conv)
        monkeypatch.setattr(cudnn_hacc, "fits_fused", fused)
        torch.testing.assert_close(net(x).float(), want, rtol=0, atol=0.03)
        assert len(conv._plans) == plans


@pytest.mark.parametrize("act", ["none", "relu", "silu", "gelu"])
def test_conv_ep_is_one_pass_on_the_fused_conv(act: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`conv_ep` (also into a channel slice): bias, residual and activation run in the fused
    conv's pass, or in one epilogue behind cuDNN's conv. Both are float32 within fp16 rounding."""
    dev, code = torch.device("cuda", 0), cnn_kernels.ACT[act]
    cnn_kernels.load(dev)
    torch.manual_seed(0)
    fn = {"none": lambda y: y, "relu": F.relu, "silu": F.silu, "gelu": F.gelu}[act]
    m = torch.nn.Conv2d(32, 64, 3, padding=1).to(dev)
    x, r = (torch.randn(1, c, 48, 48, device=dev).half().contiguous(memory_format=CL) for c in (32, 64))
    want = m(x.float())
    cnn_kernels.prepare_convs(m)
    assert m._fused
    epilogue, launched = conv_ops.epilogue, []
    monkeypatch.setattr(conv_ops, "epilogue", lambda *a, **k: launched.append(1) or epilogue(*a, **k))
    for fused, passes in ((FITS_FUSED, 0), (lambda *_: False, 1)):
        monkeypatch.setattr(cudnn_hacc, "fits_fused", fused)
        m._fused = not passes
        dest = torch.zeros(1, 80, 48, 48, device=dev).half().contiguous(memory_format=CL)
        launched.clear()
        got = cnn_kernels.conv_ep(m, x, act=code), cnn_kernels.conv_ep(m, x, act=code, r=r)
        cnn_kernels.conv_ep(m, x, act=code, out=dest[:, 8:])
        assert len(launched) == passes * 3
        for y, ref in zip((*got, dest[:, 8:72]), (want, want + r, want), strict=True):
            torch.testing.assert_close(y.float(), fn(ref), rtol=0, atol=0.02)
        assert not dest[:, :8].any()
        assert not dest[:, 72:].any()


def test_conv_reads_and_writes_channel_slices(conv: cudnn_hacc.CudnnHalfConv, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bias and ReLU too, on the fused conv (32 channels), padded on it (12) and on cuDNN's."""
    for c, fits in ((32, FITS_FUSED), (12, FITS_FUSED), (32, lambda *_: False)):
        monkeypatch.setattr(cudnn_hacc, "fits_fused", fits)
        x, w = _xw(24, 40, c=c)
        b = torch.linspace(-1, 1, c, device="cuda").half()
        src, dst = (torch.zeros(1, c + 16, 24, 40, device="cuda").half().contiguous(memory_format=CL) for _ in "xy")
        src[:, 8 : 8 + c] = x
        want = F.conv2d(x.float(), w.float(), b.float(), 1, 1).relu()
        y = conv.conv(src[:, 8 : 8 + c], w, b, (1, 1), (1, 1), act=1, out=dst[:, 8 : 8 + c])
        assert y.data_ptr() == dst[:, 8:].data_ptr()
        torch.testing.assert_close(y.float(), want, rtol=0, atol=0.02)
        assert not dst[:, :8].any()
        assert not dst[:, 8 + c :].any()


@pytest.mark.parametrize(("c", "k", "plans"), [(3, 64, 0), (69, 60, 0), (64, 9, 0), (2, 1, 0), (3, 32, 1), (64, 3, 1)])
def test_odd_channels_run_padded_on_the_fused_conv(
    conv: cudnn_hacc.CudnnHalfConv, monkeypatch: pytest.MonkeyPatch, c: int, k: int, plans: int
) -> None:
    """Channels off the multiple of 8 (NCHW or NHWC): zero-padded on the fused conv, small stems and heads on cuDNN."""
    monkeypatch.setattr(cudnn_hacc, "fits_fused", FITS_FUSED)
    conv._tune_all = False
    x, b = torch.randn(2, c, 41, 56, device="cuda").half(), torch.randn(k, device="cuda").half()
    w = (torch.randn(k, c, 3, 3, device="cuda") / (9 * c) ** 0.5).half().contiguous(memory_format=CL)
    res, out = (torch.randn(2, k, 21, 28, device="cuda").half().contiguous(memory_format=CL) for _ in "ro")
    for r, layout in ((None, torch.contiguous_format), (res, CL)):
        want = F.conv2d(x.float(), w.float(), b.float(), 2, 1).add(0 if r is None else r).relu()
        args = x.contiguous(memory_format=layout), w, b, (1, 1), (2, 2)
        for y in (conv.conv(*args, res=r, act=1), conv.conv(*args, res=r, act=1, out=out)):
            assert y.shape == want.shape
            torch.testing.assert_close(y.float(), want, rtol=0, atol=0.02)
        assert y.data_ptr() == out.data_ptr()
        w = w.clone()  # new weights, new padding
        w.mul_(-1)
    assert len(conv._plans) == plans


@pytest.mark.parametrize(("bias", "output_padding"), [(True, 0), (False, 1)])
def test_module_deconv_matches_torch(conv: cudnn_hacc.CudnnHalfConv, bias: bool, output_padding: int) -> None:  # noqa: FBT001
    """`route_convs`: the module's transposed conv (bias, output padding), also from a float32 input (cast to fp16 like
    `module_conv`), and with the activation behind it in its epilogue."""
    del conv  # the CUDA skip + self-test
    torch.manual_seed(0)
    m = torch.nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1, output_padding=output_padding, bias=bias)
    m = m.cuda().half().to(memory_format=CL)
    x = torch.randn(1, 16, 13, 17, device="cuda").half().contiguous(memory_format=CL)
    with torch.inference_mode():
        want = m.float()(x.float())
        net = nn.Sequential(m.half(), nn.Identity(), nn.ReLU())
        assert cudnn_hacc.route_convs(net.modules()) == 1
        got = m(x)
        from_float = m(x.float())  # what an autocast region hands a module
        assert torch.equal(net(x), got.relu())
    assert got.shape == want.shape
    torch.testing.assert_close(got.float(), want, rtol=0, atol=0.02)
    assert torch.equal(from_float, got)
