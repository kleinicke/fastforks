"""When a `GraphCache` gives a shape a CUDA graph by itself: only where the GPU waits for launches, and it pays off."""

from __future__ import annotations

import math
import sys

import pytest
import torch

from fastforks.shared import cuda_graphs
from fastforks.shared.cuda_graphs import GraphCache, SmallShapeGraphs, count_replays, graph_request

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(sys.platform != "linux", reason="other platforms capture every repeated shape"),
]


@pytest.fixture(autouse=True)
def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")


def _launches(x: torch.Tensor) -> torch.Tensor:
    """Launch-bound: 300 tiny kernels."""
    for _ in range(300):
        x = x + 1
    return x


def _busy(x: torch.Tensor) -> torch.Tensor:
    """GPU-bound: few large kernels."""
    for _ in range(4):
        x = (x @ x).tanh()
    return x


def _call(cache: GraphCache | SmallShapeGraphs, x: torch.Tensor, key: object = "k") -> torch.Tensor | None:
    """One request whose GPU work is done before the next, as when the caller reads each result."""
    torch.cuda.synchronize()  # `x`: on an AMD GPU even one small kernel is still queued when the request begins
    with graph_request():
        out = cache.run(key, x) if isinstance(cache, GraphCache) else cache(x)
    torch.cuda.synchronize()
    return out


def test_launch_bound_shape_gets_a_graph() -> None:
    cache = GraphCache(_launches)
    x = torch.zeros(8, device="cuda")
    assert _call(cache, x) is None  # the first request is the caller's
    with count_replays() as replays:
        for i in range(12):
            assert torch.equal(_call(cache, x + i), x + i + 300)
        assert replays[0] == 10  # after two timed eager calls
    trial = cache._trials["k"]
    assert trial.graph
    assert not cache.rejected("k")
    assert trial.replay < 0.95 * trial.eager
    cache.release()
    assert not cache._trials


def test_gpu_bound_shape_stays_eager() -> None:
    cache = GraphCache(_busy)
    x = torch.randn(3000, 3000, device="cuda")
    with count_replays() as replays:
        for _ in range(8):
            _call(cache, x)
        assert replays[0] == 0
    assert cache._trials["k"].graph is False
    assert cache.rejected("k")


@pytest.mark.parametrize("reason", ["no gain", "memory"])
def test_graph_that_is_not_worth_it_is_dropped(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    if reason == "memory":
        monkeypatch.setattr(cuda_graphs, "_fits", lambda pool, _device: pool == 0)
    else:
        monkeypatch.setattr(cuda_graphs, "_WORTH", 0.0)
        monkeypatch.setattr(cuda_graphs, "_HOST_BOUND_AMD", math.inf)
    cache = GraphCache(_launches)
    x = torch.zeros(8, device="cuda")
    with count_replays() as replays:
        for i in range(16):
            out = _call(cache, x + i)
            assert out is None or torch.equal(out, x + i + 300)
        assert replays[0] == (0 if reason == "memory" else 8)  # five to settle, three timed
    assert not cache.graphs


@pytest.mark.parametrize(("host", "replay", "stays"), [(11.0, 11.5, "amd"), (5.0, 11.5, "none"), (5.0, 10.0, "all")])
def test_host_bound_calls_keep_a_graph_that_is_not_slower_on_amd(host: float, replay: float, stays: str) -> None:
    trial = cuda_graphs._Trial()
    trial.eager, trial.host = 12.0, host
    assert (replay <= trial.worth() * trial.eager) is (stays == "all" or (stays == "amd" and bool(torch.version.hip)))


def test_full_device_gets_its_graph_once_there_is_room(monkeypatch: pytest.MonkeyPatch) -> None:
    room = [False]
    monkeypatch.setattr(cuda_graphs, "_fits", lambda _pool, _device: room[0])
    cache = GraphCache(_launches)
    x = torch.zeros(8, device="cuda")
    for free in room[0], True:
        room[0] = free
        with count_replays() as replays:
            for _ in range(24):
                _call(cache, x)
                torch.cuda.synchronize()
            assert (replays[0] > 0) is free
            assert bool(cache.graphs) is free


def test_timing_decides_above_the_size_limit_too() -> None:
    x = torch.zeros(1, 1, 64, 64, device="cuda")
    for size, captured in ((None, True), (lambda _: sys.maxsize, False)):
        graphs = SmallShapeGraphs(_launches, pixels=1, size=size)
        for _ in range(12):
            assert torch.equal(_call(graphs, x), x + 300)
        assert graphs.cache is not None
        assert bool(graphs.cache.graphs) is captured
        with graph_request(allow_replay=True):  # forced admission: nothing is timed, the limit holds
            assert torch.equal(graphs(x), x + 300)
        assert not graphs.cache.graphs


def test_changing_sizes_stop_capturing() -> None:
    graphs = SmallShapeGraphs(_launches, pixels=10**6, one_shape=True)
    assert graphs.cache is not None
    captures = 0
    capture = graphs.cache._capture

    def counted(inputs: tuple[torch.Tensor, ...]) -> object:
        nonlocal captures
        captures += 1
        return capture(inputs)

    graphs.cache._capture = counted
    sizes = [torch.zeros(1, 1, 1, n, device="cuda") for n in (8, 16)]
    for i in range(160):  # five calls per size: a graph would replay once or twice and go again
        x = sizes[i // 5 % 2]
        assert torch.equal(_call(graphs, x), x + 300)
    assert captures <= 3
    for _ in range(80):  # one size at last: it gets its graph
        _call(graphs, sizes[0])
    assert graphs.cache.graphs


def test_verdict_of_queued_calls_is_checked_on_an_idle_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A warm-up loop that never waits for the GPU must not cost the synchronised calls after it their graph."""
    cache = GraphCache(_launches)
    x, work = torch.zeros(8, device="cuda"), torch.randn(4000, 4000, device="cuda")
    monkeypatch.setattr(cuda_graphs, "_LAUNCH_BOUND", 0.0)  # earlier work hides the waits: "GPU-bound"
    for _ in range(6):
        work @ work
        with graph_request():
            cache.run("k", x)
        torch.cuda.synchronize()
    first = cache._trials["k"]
    assert first.graph is False
    assert first.queued
    assert not cache.rejected("k")  # not settled yet
    monkeypatch.undo()
    for _ in range(3):
        work @ work
        with graph_request():
            assert cache.run("k", x) is None
    assert cache._trials["k"] is first
    torch.cuda.synchronize()
    with count_replays() as replays:
        for i in range(8):
            assert torch.equal(_call(cache, x + i), x + i + 300)
        assert replays[0] == 6  # after two timed eager calls
    assert not cache._trials["k"].queued


@pytest.mark.parametrize("other_graph", [False, True])
def test_a_gpu_kept_busy_by_another_process_is_asked_again(
    monkeypatch: pytest.MonkeyPatch, *, other_graph: bool
) -> None:
    """Its time slices look like GPU work of ours; the shape gets its graph once they are gone."""
    cache = GraphCache(_launches)
    x = torch.zeros(8, device="cuda")
    if other_graph:
        for _ in range(4):
            _call(cache, torch.zeros(9, device="cuda"), "other")
        assert cache.graphs
    monkeypatch.setattr(cuda_graphs, "_CHECK_AGAIN", 5)
    monkeypatch.setattr(cuda_graphs, "_LAUNCH_BOUND", 0.0)
    for _ in range(4):
        _call(cache, x)
    assert cache.rejected("k")
    assert not cache._trials["k"].queued
    monkeypatch.setattr(cuda_graphs, "_LAUNCH_BOUND", 1e9)
    with count_replays() as replays:
        for i in range(12):
            out = _call(cache, x + i)
            assert out is None or torch.equal(out, x + i + 300)
        assert 4 <= replays[0] <= 6
    assert not cache._trials["k"].queued


def test_unmeasured_forward_runs_only_in_captures() -> None:
    """A forward that updates its inputs in place must not run for a measurement next to the caller's own step."""

    def step(state: torch.Tensor) -> torch.Tensor:
        assert torch.cuda.is_current_stream_capturing()
        return state.add_(1).clone()

    cache = GraphCache(step, capture_warmup=False, measure=False)
    state = torch.zeros(4, device="cuda")
    assert _call(cache, state) is None
    assert torch.equal(_call(cache, state), state + 1)


def test_streamed_calls_never_wait_for_the_timing() -> None:
    """Without a sync between requests the cache reads its events later instead of blocking the host."""
    cache = GraphCache(_busy)
    x = torch.randn(3000, 3000, device="cuda")
    for _ in range(4):
        with graph_request():
            cache.run("k", x)
    assert not torch.cuda.current_stream().query()
    torch.cuda.synchronize()


def test_rejected_graphs_make_the_next_shapes_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many shapes whose graph saves nothing: not each of them pays for a capture that is thrown away."""
    monkeypatch.setattr(cuda_graphs, "_LAUNCH_BOUND", math.inf)  # let GPU-bound calls try a graph
    cache = GraphCache(_busy)
    shapes = [torch.randn(n, n, device="cuda") for n in range(1500, 1512)]
    captures = 0
    capture = cache._capture

    def counted(inputs: tuple[torch.Tensor, ...]) -> object:
        nonlocal captures
        captures += 1
        return capture(inputs)

    monkeypatch.setattr(cache, "_capture", counted)
    for x in shapes:
        for _ in range(14):
            _call(cache, x, len(x))
    assert captures <= 5  # 12 if each shape had its own try
