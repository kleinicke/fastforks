"""A CUDA graph reads the memory of its capture again on every replay: that memory must live as long as the graph."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import weakref
from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import family_smoke
import fastforks
from fastforks import InputError
from fastforks._core import kernels
from fastforks._core.bench import bench_inputs
from fastforks.shared import cuda_graphs

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = [pytest.mark.slow, pytest.mark.gpu, pytest.mark.model, pytest.mark.usefixtures("graph_lifecycle")]
_SIZES = 6  # more than a small cache of tables holds


class _Reads(TorchDispatchMode):
    """The CUDA tensors that the operations and kernels of one capture read but did not make."""

    def __init__(self) -> None:
        super().__init__()
        self.made: set[int] = set()
        self.outside: dict[int, tuple[StorageWeakRef, str]] = {}

    def read(self, args: Any) -> None:
        for t in tree_leaves(args):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                storage = t.untyped_storage()
                if storage._cdata not in self.made:
                    self.outside.setdefault(storage._cdata, (StorageWeakRef(storage), f"{t.dtype} {tuple(t.shape)}"))

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        self.read((args, kwargs))
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.is_cuda and t.untyped_storage()._cdata not in self.outside:
                self.made.add(t.untyped_storage()._cdata)
        return out

    def freed(self) -> set[str]:
        return {what for storage, what in self.outside.values() if storage.expired()}


@pytest.fixture
def captures(monkeypatch: pytest.MonkeyPatch) -> list[tuple[weakref.ref, _Reads]]:
    """Every graph captured from now on, with what it read."""
    found: list[tuple[weakref.ref, _Reads]] = []
    reads: list[_Reads] = []
    launch, hold, capture = (
        kernels.PreparedLaunch.__call__,
        cuda_graphs.capture_uploads,
        cuda_graphs.GraphCache._capture_once,
    )
    recording = False

    def launched(self: Any, grid: Any, block: Any, *args: Any, **kw: Any) -> None:
        if recording:
            reads[-1].read(args)
        launch(self, grid, block, *args, **kw)

    @contextlib.contextmanager
    def held() -> Generator[list[torch.Tensor]]:
        nonlocal recording
        reads.append(_Reads())
        recording = True
        try:
            with hold() as uploads, reads[-1]:
                yield uploads
        finally:
            recording = False

    def captured(self: Any, *args: Any, **kw: Any) -> Any:
        out = capture(self, *args, **kw)
        found.append((weakref.ref(out[0][0]), reads[-1]))
        return out

    monkeypatch.setattr(kernels.PreparedLaunch, "__call__", launched)
    monkeypatch.setattr(cuda_graphs, "capture_uploads", held)
    monkeypatch.setattr(cuda_graphs.GraphCache, "_capture_once", captured)
    monkeypatch.setattr(cuda_graphs.GraphCache, "_much_larger", lambda _self, _x: False)  # keep the graphs
    return found


@pytest.mark.filterwarnings("ignore:.*without intrinsics")  # metric3d: the assumed camera is fine here
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize(("task", "ref"), family_smoke.default_models())
def test_graphs_outlive_nothing_they_read(
    task: str,
    ref: str,
    mode: str,
    captures: list[tuple[weakref.ref, _Reads]],
) -> None:
    """Other image sizes push tables out of the caches that a model keeps: none that a live graph reads may be freed."""
    if mode not in family_smoke.modes_of(ref, task, (mode,)):
        pytest.skip(f"{ref} has no {mode}")
    model: Any = fastforks.load(ref, device="cuda", mode=mode)
    size = family_smoke._size(model)

    def call(change: int) -> None:
        h, w = (max(n + change * 28, 56) for n in (size.height, size.width))
        with contextlib.suppress(InputError):  # too small, or one size only
            args, kw = bench_inputs(model, dataclasses.replace(size, height=h, width=w))
            model(*args, **kw)

    for sign in (1, -1):  # some models drop their graphs for larger images, some for smaller ones
        for _ in range(5):
            call(0)
        for i in range(1, _SIZES + 1):
            call(sign * i)
            gc.collect()
            freed = set().union(*(reads.freed() for graph, reads in captures if graph() is not None))
            assert not freed, f"a CUDA graph reads freed memory: {sorted(freed)} (`retain_for_cuda_graph`)"
    if not captures:
        pytest.skip("no CUDA graph")
