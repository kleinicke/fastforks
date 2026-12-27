"""A model that owns a `SmallShapeGraphs` of its own method is freed by refcount, without the cycle collector.

Captures and side streams use shared streams: cuBLAS keeps a 32 MB workspace per stream for the life of the process,
so a new stream per capture or per loaded model left 32 MB behind each time (depth-pro, sam3 kernels).
"""

from __future__ import annotations

import copy
import gc
import weakref

import pytest
import torch

from fastforks._optimize.fold import fold_bn
from fastforks.shared.cuda_graphs import GraphCache, SmallShapeGraphs, capture_stream, side_stream


class _Owner:
    def __init__(self, pixels: int = 10, *, one_shape: bool = False) -> None:
        self._graphs = SmallShapeGraphs(self._forward, pixels=pixels, one_shape=one_shape)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ x + 1


@pytest.mark.slow
def test_owner_is_freed_without_gc():
    gc.collect()
    gc.disable()
    try:
        owner = _Owner()
        ref = weakref.ref(owner)
        assert owner._graphs(torch.zeros(1, 1, 2, 2)).sum() == 4  # CPU input: runs eagerly through the method
        del owner
        assert ref() is None
    finally:
        gc.enable()


class _Unpacks(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, c, h, w = x.shape
        a, b = x.chunk(2, 1)
        return torch.cat((b, a), 1).reshape(-1, c, h * w)


def test_a_traced_network_is_freed_without_gc():
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8), _Unpacks()).eval()
    gc.collect()
    gc.disable()
    try:
        folded, _ = fold_bn(net)
        assert isinstance(folded, torch.fx.GraphModule)
        x = torch.rand(1, 3, 8, 8)
        assert torch.equal(copy.deepcopy(folded)(x), folded(x))
        refs = [weakref.ref(t) for n in (net, folded) for t in (*n.parameters(), *n.buffers())]
        del net, folded
        assert not [r for r in refs if r() is not None]
    finally:
        gc.enable()


def _allocated_mb() -> float:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated() / 2**20


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_captures_leave_no_memory_behind():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    dev = torch.device("cuda", torch.cuda.current_device())
    assert capture_stream("cuda") is capture_stream(dev)
    assert side_stream(dev) is side_stream("cuda", 0)
    assert len({capture_stream(dev), side_stream(dev, 0), side_stream(dev, 1)}) == 3
    x = torch.randn(1, 1, 64, 64, device=dev)
    left = []
    for _ in range(4):  # a new model each time: its graph is captured on the second call
        owner = _Owner(pixels=64 * 64)
        for _ in range(3):
            torch.testing.assert_close(owner._graphs(x), x @ x + 1)
        assert owner._graphs.cache is not None
        assert len(owner._graphs.cache.graphs) == 1
        del owner
        left.append(_allocated_mb())
    assert left[1:] == left[:-1], f"MB left after each model: {left}"


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_one_shape_drops_the_graph_before_a_smaller_input():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    graph = _Owner(pixels=64 * 64, one_shape=True)
    x = torch.randn(1, 1, 64, 64, device="cuda")
    y = torch.randn(1, 1, 32, 32, device="cuda")
    cache = graph._graphs.cache
    assert cache is not None
    for _ in range(4):
        graph._graphs(x)
        graph._graphs(y)
        assert not cache.graphs
    graph._graphs(x)
    captured = graph._graphs(x)
    assert len(cache.graphs) == 1
    torch.testing.assert_close(graph._graphs(y), y @ y + 1)
    assert not cache.graphs
    torch.testing.assert_close(captured, graph._graphs(x))
    assert not cache.graphs


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_direct_capture_retries_with_a_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    cache = GraphCache(torch.square, capture_warmup=False)
    original = cache._capture_once
    attempts = []

    def capture(inputs, *, warmup):
        attempts.append(warmup)
        if not warmup:
            msg = "This operator needs the capture stream warmed first"
            raise RuntimeError(msg)
        return original(inputs, warmup=warmup)

    monkeypatch.setattr(cache, "_capture_once", capture)
    x = torch.randn(64, device="cuda")
    assert cache.run(x.shape, x) is None
    torch.testing.assert_close(cache.run(x.shape, x), x.square(), atol=0, rtol=0)
    torch.testing.assert_close(cache.run(x.shape, 2 * x), (2 * x).square(), atol=0, rtol=0)
    assert attempts == ([False, True] if torch.cuda.get_allocator_backend() == "native" else [True])
    cache.release()
