"""GraphCache with list / dict outputs (DINOv3, SAM 3) and a failing capture (eager fallback)."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import textwrap
import weakref
from typing import Any, cast

import numpy as np
import pytest
import torch

from fastforks._core.runner import Runner
from fastforks._core.upload import retain_for_cuda_graph, to_device
from fastforks.shared import cuda_graphs, pil_resize
from fastforks.shared.cuda_graphs import (
    GraphCache,
    TunableImageGraph,
    TunablePairGraph,
    count_replays,
    graph_request,
)

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("graph_lifecycle")]

# A forward that fails during capture after allocating (intermediates, cuBLAS workspace), and graphs that are evicted
# and released: under cudaMallocAsync, a captured allocation freed after a failed capture aborted the process.
_ASYNC_SCRIPT = textwrap.dedent(
    """
    import warnings

    import torch
    from fastforks.shared import pil_resize
    from fastforks.shared.cuda_graphs import GraphCache, _GRAPH_ADMISSION

    _GRAPH_ADMISSION.set(True)
    assert torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync"
    w = torch.randn(256, 256, device="cuda")

    def failing(x):
        y = torch.relu(x @ w)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("synthetic failure after allocating during capture")
        return y * 1.5

    def fine(x):
        return torch.relu(x @ w) + 1

    for forward, captures in ((failing, False), (fine, True)):
        cache = GraphCache(forward, graphs=1, stale=1)
        for rows in (64, 64, 128, 128):  # the second shape evicts the first graph
            x = torch.randn(rows, 256, device="cuda")
            for _ in range(3):
                out = cache.run(rows, x)
                if out is not None:
                    torch.testing.assert_close(out, forward(x))
            assert bool(cache.graphs) == captures
        cache.release()
        torch.cuda.synchronize()

    # A second live shape can free a prior graph's cuBLAS workspace during capture warm-up. Both replays still work.
    cache = GraphCache(fine, graphs=2)
    x = torch.randn(64, 256, device="cuda")
    want = fine(x)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Attempting uncaptured free of a captured allocation")
        for key in ("a", "a", "b", "b", "a"):
            out = cache.run(key, x)
            if out is not None:
                torch.testing.assert_close(out, want)
        assert len(cache.graphs) == 2
    cache.release()
    torch.cuda.synchronize()
    print("survived")
    """
)


def test_failed_capture_under_cuda_malloc_async_does_not_abort():
    """ComfyUI's default allocator: a failed capture stays eager instead of aborting the process (RIFE kernels)."""
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}
    p = subprocess.run(
        [sys.executable, "-c", _ASYNC_SCRIPT], env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert p.returncode == 0, p.stderr[-4000:]
    assert "survived" in p.stdout


def test_async_graph_pool_returns_unused_memory():
    """Releasing a graph, including on a larger input, returns its separate CUDA driver pool."""
    script = textwrap.dedent(
        """
        import contextvars
        import ctypes
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        import torch
        from fastforks._core.kernels import _libcuda
        from fastforks.shared import cuda_graphs

        cuda_graphs._GRAPH_ADMISSION.set(True)
        assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
        device = torch.cuda.current_device()

        def graph_reserved():
            torch.cuda.synchronize()
            value = ctypes.c_uint64()
            reserved_mem_current = 2  # CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT
            assert _libcuda().cuDeviceGetGraphMemAttribute(device, reserved_mem_current, ctypes.byref(value)) == 0
            return value.value

        def forward(x):
            result = x.repeat(32 * 1024, 1).sum(0)
            if fail and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("replacement graph failed")
            return result

        small = torch.ones(1024, device="cuda")
        large = torch.ones(4096, device="cuda")
        baseline = graph_reserved()
        for action in ("release", "grow", "failed replacement"):
            fail = False
            cache = cuda_graphs.GraphCache(forward, graphs=1, stale=1)
            assert cache.run("small", small) is None
            result = cache.run("small", small)
            assert result is not None
            assert graph_reserved() > baseline
            if action == "grow":
                assert cache.run("large", large) is None
            elif action == "release":
                cache.release()
            else:
                fail = True
                assert cache.run("alternate", small) is None
                assert cache.run("alternate", small) is None
            assert not cache.graphs
            assert graph_reserved() == baseline
            torch.testing.assert_close(result, small * (32 * 1024))

        # Pause the capture request just after the cache unlocks, while release runs in another thread.
        fail = False
        ready, resume = Event(), Event()
        empty_cache = cuda_graphs.empty_graph_cache

        def wait_after_replay(device, *, released):
            if not released:
                ready.set()
                assert resume.wait(timeout=10)
            empty_cache(device, released=released)

        cache = cuda_graphs.GraphCache(forward)
        assert cache.run("small", small) is None
        cuda_graphs.empty_graph_cache = wait_after_replay
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(contextvars.copy_context().run, cache.run, "small", small)
            try:
                assert ready.wait(timeout=10)
                assert graph_reserved() > baseline
                cache.release()
                assert graph_reserved() == baseline
            finally:
                resume.set()
            torch.testing.assert_close(future.result(timeout=10), small * (32 * 1024))
        """
    )
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}
    p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60, check=False)
    assert p.returncode == 0, p.stderr[-4000:]


@pytest.mark.parametrize("abandoned_graph", [False, True], ids=["ordinary", "abandoned-graph"])
def test_failed_capture_is_logged(caplog: pytest.LogCaptureFixture, *, abandoned_graph: bool):
    def forward(x: torch.Tensor) -> torch.Tensor:
        y = x * 2  # the graph is not empty (an empty one warns, an error under pytest's filters)
        if torch.cuda.is_current_stream_capturing():
            msg = "unsupported op during capture"
            raise RuntimeError(msg)
        return y

    cache = GraphCache(forward)
    x = torch.ones(4, device="cuda")
    if abandoned_graph and torch.cuda.get_allocator_backend() != "native":
        pytest.skip("deferred graph collection requires the native CUDA allocator")
    automatic_gc = gc.isenabled()
    old_graph = None
    if abandoned_graph:
        gc.disable()
    try:
        if abandoned_graph:
            stale = GraphCache(torch.square)
            assert stale.run("old", x) is None
            assert stale.run("old", x) is not None
            old_graph = weakref.ref(stale.graphs["old"][0])
            cycle: list[object] = [stale]
            cycle.append(cycle)
            del cycle, stale
            assert old_graph() is not None
        with caplog.at_level("WARNING", logger="fastforks"):
            cache.run("k", x)
            cache.run("k", x)
        assert "CUDA graph capture failed" in caplog.text
        assert "unsupported op during capture" in caplog.text
        if old_graph is not None:
            assert old_graph() is None
            healthy = GraphCache(torch.square)
            assert healthy.run("new", x) is None
            assert torch.equal(healthy.run("new", x), x.square())
            healthy.release()
    finally:
        if abandoned_graph and automatic_gc:
            gc.enable()


@pytest.fixture(autouse=True)
def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")


def test_graph_keeps_an_evicted_lookup_table_until_release():
    lookup = [torch.full((4,), 2.0, device="cuda")]
    reference = weakref.ref(lookup[0])

    def forward(x: torch.Tensor) -> torch.Tensor:
        table = lookup[0]
        retain_for_cuda_graph(table)
        return x + table

    cache = GraphCache(forward)
    x = torch.ones(4, device="cuda")
    expected = torch.full_like(x, 3)
    assert cache.run("key", x) is None
    held = cache.run("key", x)
    assert torch.equal(held, expected)
    lookup.clear()
    assert reference() is not None

    with torch.cuda.stream(torch.cuda.Stream()):
        actual = cache.run("key", x)
    cache.release()

    assert reference() is None
    assert torch.equal(actual, expected)
    assert torch.equal(held, expected)


def test_graph_keeps_pillow_resize_tables_after_cache_eviction() -> None:
    x = torch.randint(0, 256, (1, 3, 37, 43), device="cuda", dtype=torch.uint8)
    size = (23, 29)
    expected = pil_resize.pil_bilinear(x, size)
    tables = [weakref.ref(t) for _, idx, k in pil_resize.pil_passes(x.shape, size, x.device) for t in (idx, k)]
    cache = GraphCache(lambda image: pil_resize.pil_bilinear(image, size))
    assert cache.run("key", x) is None
    assert torch.equal(cache.run("key", x), expected)
    pil_resize._cached_pil_taps.cache_clear()  # simulate eviction by unrelated image sizes
    assert all(t() is not None for t in tables)
    assert torch.equal(cache.run("key", x.flip(-1)), pil_resize.pil_bilinear(x.flip(-1), size))
    cache.release()
    assert all(t() is None for t in tables)


def test_replay_measurement_counts_only_executed_graphs():
    cache = GraphCache(lambda x: x + 1)
    x = torch.arange(8.0, device="cuda")
    with count_replays() as outer:
        assert cache.run("k", x) is None
        assert outer == [0]
        with count_replays() as inner:
            assert torch.equal(cache.run("k", x), x + 1)
        assert outer == [0]
        assert torch.equal(cache.run("k", x + 1), x + 2)
    assert inner == outer == [1]
    cache.release()


def test_structured_outputs_replay_fresh_copies():
    def forward(x: torch.Tensor) -> dict[str, object]:
        return {"a": x * 2, "b": [x + 1, x - 1]}

    cache = GraphCache(forward)
    x = torch.arange(8.0, device="cuda")
    assert cache.run("k", x) is None  # first call of a key: the caller runs eagerly
    first = cache.run("k", x)  # captured
    assert len(cache.graphs) == 1
    second = cache.run("k", x + 10)  # replayed on new data
    assert torch.equal(first["a"], x * 2)
    assert torch.equal(second["a"], (x + 10) * 2)
    assert torch.equal(second["b"][1], x + 9)
    assert first["a"].data_ptr() != second["a"].data_ptr()  # fresh tensors, not the static buffers


def test_repeated_steps_wait_until_the_next_request():
    cache = GraphCache(lambda x: x * 2)
    x = torch.ones(4, device="cuda")
    with graph_request():
        for _ in range(4):
            assert cache.run("k", x) is None
        with graph_request():
            assert cache.run("k", x) is None
        assert cache.defer_first_request("lazy")
    with graph_request():
        torch.testing.assert_close(cache.run("k", x), x * 2)
        assert not cache.defer_first_request("lazy")
        torch.testing.assert_close(cache.run("lazy", x), x * 2)
        for _ in range(2):
            assert cache.run("new size", x) is None
    cache.release()


def test_capture_failure_falls_back_to_eager():
    calls = {"capturing": 0}

    def forward(x: torch.Tensor) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            calls["capturing"] += 1
            msg = "unsupported op during capture"
            raise RuntimeError(msg)
        return x * 2

    cache = GraphCache(forward)
    x = torch.ones(4, device="cuda")
    assert cache.run("k", x) is None
    assert cache.run("k", x) is None  # capture fails: no exception, the key stays eager
    assert not cache.graphs
    assert cache.run("k", x) is None
    assert calls["capturing"] == 1  # not retried
    assert torch.equal(forward(x), x * 2)  # the device is usable after the failed capture


def test_an_operation_refused_in_a_capture_leaves_no_error():
    # reading a value back is refused by the driver; on Windows the next launch after the capture then raised as well
    def forward(x: torch.Tensor) -> torch.Tensor:
        y = x * 2
        return y + 1 if y.sum() > 0 else y

    cache = GraphCache(forward)
    x = torch.ones(4, 3, 8, 8, device="cuda")
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    for _ in range(3):
        assert cache.run("k", x) is None
        torch.testing.assert_close(x.to(torch.float16, memory_format=torch.channels_last).float(), x)
        torch.testing.assert_close(forward(x), x * 3)
        torch.rand(1, device="cuda")  # PyTorch's generator took the capture for still running
    assert not cache.graphs
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() <= reserved + 2 * 2**20  # the capture stream's small segment


_PAGE = 20 * 2**20  # the native allocator's large-pool page (expandable segments) / small-buffer segment size


@pytest.mark.parametrize(
    "forward",
    [
        lambda x: (x * 2).relu() + 1,  # small intermediates
        lambda x: (x.repeat(4, 1) * 3).sum(0),  # large intermediates (32 MiB)
        lambda x: (x[:1024] @ x[:1024].T).softmax(-1),  # cuBLAS (its workspace moves into the graph pool)
    ],
    ids=["small", "large", "matmul"],
)
def test_graph_pool_adds_only_the_intermediates(forward):
    """Native reserved memory of the replays <= eager reserved + the graph's intermediates in pages.

    A graph's private pool keeps its intermediates reserved (one page at least); anything above that is the eager or
    warm-up blocks kept next to it (igev++ once reserved twice its eager memory).
    """
    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("the 20 MiB reservation bound applies to the native CUDA allocator")
    x = torch.rand(2048, 1024, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    forward(x)
    torch.cuda.synchronize()
    inter, eager = torch.cuda.max_memory_allocated() - base, torch.cuda.max_memory_reserved()
    cache = GraphCache(forward)
    for _ in range(3):  # eager, capture, replay
        cache.run("k", x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        cache.run("k", x)
    torch.cuda.synchronize()
    pages = -(-inter // _PAGE) * _PAGE + 2 * 2**20  # large pages + one small segment
    assert torch.cuda.max_memory_reserved() <= eager + pages, (inter, eager, torch.cuda.max_memory_reserved())
    cache.release()


def test_a_much_larger_shape_frees_the_small_graphs():
    """A GPU-bound shape must not run next to the pool of a small shape's graph (kernels reserved memory)."""
    cache = GraphCache(lambda x: x * 2)
    small = torch.ones(64, device="cuda")
    cache.run("s", small)
    assert cache.run("s", small) is not None
    assert len(cache.graphs) == 1
    assert cache.run("same size", small) is None  # not larger: the graph stays
    assert len(cache.graphs) == 1
    assert cache.run("large", torch.ones(256, device="cuda")) is None  # eager, and the small graph is released
    assert not cache.graphs
    cache.run("s", small)  # a returning shape captures again on its repeat
    assert cache.run("s", small) is not None


def test_a_batch_and_single_inputs_in_turn_both_get_a_graph():
    """The larger shape frees the smaller one's graph, but keeps its own count of calls, so both settle."""
    cache = GraphCache(lambda x: x * 2, capture_after=3, measure=False)
    for _ in range(12):
        for n in (8, 1):
            x = torch.ones(n, 64, device="cuda")
            out = cache.run(n, x)
            assert out is None or torch.equal(out, x * 2)
    assert set(cache.graphs) == {8, 1}


def test_small_pools_hold_a_graph_per_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server's batches of 1 to N items: each size gets its graph while the shared pool is small."""
    cache = GraphCache(lambda x: x * 2, graphs=1)
    batches = [torch.ones(n, 4, device="cuda") for n in (6, 5, 4, 3)]
    for x in batches:
        cache.run(len(x), x)
        assert torch.equal(cache.run(len(x), x), x * 2)
    assert set(cache.graphs) == {6, 5, 4, 3}
    monkeypatch.setattr(cuda_graphs, "_MORE_BYTES", 0)
    x = torch.ones(2, 4, device="cuda")
    cache.run(2, x)
    assert cache.run(2, x) is None  # no graph of the four is stale
    cache.release()
    assert cache._pool_bytes == 0


def test_shared_input_requires_matching_layout_and_survives_eviction():
    cache = GraphCache(lambda x, image: x + image, graphs=2, stale=1, share_inputs=(1,), measure=False)

    def capture(key, x, image):
        assert cache.run(key, x, image) is None
        assert torch.equal(cache.run(key, x, image), x + image)
        return cache.graphs[key][1][1].data_ptr()

    x = torch.arange(9.0, device="cuda").reshape(3, 3)
    a = torch.full_like(x, 4)
    first = capture("a", x, a)
    assert capture("b", x, a + 2) == first
    # "a" is evicted, while "b" still owns the shared buffer.
    assert capture("c", x, (a + 3).T) != first
    assert torch.equal(cache.run("b", x, a + 9), x + a + 9)
    cache.release()
    assert not cache.graphs


@pytest.mark.parametrize("data", [[1.0, -1.0], np.array([1.0, -1.0])], ids=["list", "numpy"])
def test_uploads_in_a_capture_outlive_the_staging_allocator(data):
    from fastforks._core.upload import device_tensor  # noqa: PLC0415

    def forward(x):
        scale = to_device(torch.tensor([2.0, 3.0]), x.device)
        shift = device_tensor(data, device=x.device, dtype=x.dtype)
        return x * scale + shift

    cache = GraphCache(forward)
    x = torch.ones(4, 2, device="cuda")
    assert cache.run("k", x) is None  # first call of a key: the caller runs eagerly
    cache.run("k", x)  # captured
    graph = cache.graphs["k"][0]
    assert len(graph.uploads) == 2  # the pinned staging buffers, held with the graph
    for _ in range(8):  # freed pinned blocks are reused with other values
        to_device(torch.full((2,), 9.0), "cuda")
    torch.cuda.synchronize()
    torch.testing.assert_close(cache.run("k", x), torch.tensor([[3.0, 2.0]] * 4, device="cuda"))


def test_uploads_in_a_bare_capture_raise():
    from fastforks._core.upload import to_device  # noqa: PLC0415

    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    x = torch.zeros(2, device="cuda")
    with torch.cuda.stream(side), pytest.raises(RuntimeError, match="capture_uploads"):  # noqa: PT012
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            x.add_(1)  # not an empty graph
            to_device(torch.ones(2), "cuda")
        finally:
            graph.capture_end()


def test_tunable_crop_bypasses_capture_for_compiled_modules() -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")

    class Crop(TunableImageGraph, Runner):
        def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
            return image.square()

    runner = Crop(cast("Any", None))
    x = torch.randn(1, 3, 32, 32, device="cuda")
    compiled = torch.compile(runner._net, backend="eager", fullgraph=True)
    for _ in range(3):
        assert torch.equal(compiled(x), x.square())
    assert runner._graphs is None

    with count_replays() as replays:
        for _ in range(3):
            assert torch.equal(runner._net(x), x.square())
        assert replays[0] == 2
    runner.release_graphs()
    with graph_request(allow_replay=False):
        assert torch.equal(runner._net(x), x.square())
    assert not runner._graphs.cache.graphs
    with count_replays() as replays:
        for _ in range(3):
            assert torch.equal(runner._net(x), x.square())
        assert replays[0] == 2
    runner.release_graphs()


def test_tunable_pair_requires_admission_and_preserves_returned_tensors() -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")

    class Pair(TunablePairGraph, Runner):
        def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"flow": image1 - image2}

    runner = Pair(cast("Any", None))
    x, y = torch.randn(2, 1, 3, 32, 32, device="cuda")
    with graph_request(allow_replay=False):
        for _ in range(3):
            assert torch.equal(runner(x, y)["flow"], x - y)
        assert runner._pair_graphs is None

    with count_replays() as replays:
        for _ in range(2):
            first = runner(x, y)["flow"]
        second = runner(y, x)["flow"]
        with graph_request(allow_replay=False):
            assert torch.equal(runner(x, x)["flow"], x - x)
        assert replays[0] == 2
        # A different eager size releases the old pool. Returning to the original pair warms up again.
        with graph_request(allow_replay=False):
            runner(x[..., :-1], y[..., :-1])
        assert torch.equal(runner(x, y)["flow"], x - y)
        assert replays[0] == 2
    runner.release_graphs()
    assert torch.equal(first, x - y)
    assert torch.equal(second, y - x)


@pytest.mark.gpu
def test_uploads_take_every_layout():
    x = torch.arange(48.0).view(2, 3, 2, 4)
    views = x, x[0, 0, 0].expand(5, 4), x[0, :1].expand(3, 2, 4), torch.arange(9).unfold(0, 4, 1), x[..., ::2], x[:0]
    for t in (*views, x.contiguous(memory_format=torch.channels_last), x.pin_memory()):
        up = to_device(t, "cuda")
        assert up.is_cuda
        assert torch.equal(up.cpu(), t)
