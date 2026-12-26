"""Small host values onto the device without a host sync.

`torch.tensor(values, device="cuda")` copies from pageable memory, which waits for the copy and so empties the
launch queue; under Windows' WDDM, where each launch costs more, a few of these per call cost milliseconds.
`device_tensor` stages the values in pinned memory and copies them asynchronously instead. PyTorch's caching host
allocator keeps the staging buffer alive until the copy has run, so the values can't be overwritten early.

Inside a CUDA graph capture an upload becomes a copy node that every replay repeats from the same host memory, so the
staging buffer must outlive the graph instead: `capture_uploads` collects those buffers for the capturing code to keep
with its graph (`fastforks.shared.cuda_graphs` does), and an upload in a capture without it raises.
Immutable device lookup tables borrowed from a cache may use the same owner without a copy.

The other direction, `to_host`, reads device tensors back through pinned buffers with one wait for all of them:
a pageable copy of a full-image map costs about 1 ms more and every `.cpu()` waits on its own.
"""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Generator

    import torch
else:
    torch = lazy("torch")


_capture = threading.local()  # .uploads: the tensors owned by the capture open on this thread


@contextlib.contextmanager
def capture_uploads() -> Generator[list[torch.Tensor]]:
    """Around a CUDA graph capture: the tensors needed by replay on this thread.

    Keep the list as long as the graph: replays read pinned staging buffers and immutable captured tables again.
    """
    outer = getattr(_capture, "uploads", None)
    held: list[torch.Tensor] = []
    _capture.uploads = held
    try:
        yield held
    finally:
        _capture.uploads = outer


def capture_uploads_active() -> bool:
    """Whether this thread is retaining external inputs for a Fastforks graph recording."""
    return getattr(_capture, "uploads", None) is not None


def retain_for_cuda_graph(*tensors: torch.Tensor) -> None:
    """Keep immutable inputs allocated before recording alive until the graph is released."""
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return
    held = getattr(_capture, "uploads", None)
    if held is not None:
        held.extend(tensors)


def _staged(pinned: torch.Tensor) -> torch.Tensor:
    """`pinned`, kept by the open `capture_uploads` list when the current stream is capturing a CUDA graph.

    Raises:
        RuntimeError: A capture without `capture_uploads`, whose replays would read a freed (reused) host buffer.
    """
    if torch.cuda.is_current_stream_capturing():
        held = getattr(_capture, "uploads", None)
        if held is None:
            msg = "a host upload inside a CUDA graph capture needs `capture_uploads` to keep its staging buffer"
            raise RuntimeError(msg)
        held.append(pinned)
    return pinned


def device_tensor(data: Any, *, device: torch.device | str, dtype: torch.dtype | None = None) -> torch.Tensor:  # noqa: ANN401 - whatever torch.tensor takes
    """`torch.tensor(data, dtype=dtype, device=device)`, without a host sync on CUDA."""
    device = torch.device(device)
    if isinstance(data, torch.Tensor):  # torch.tensor would copy it (and warn); a CUDA tensor cannot be pinned
        return data.to(device, dtype).clone()
    if device.type != "cuda" or torch.compiler.is_compiling() or torch.jit.is_tracing():  # traced: a constant
        return torch.tensor(data, dtype=dtype, device=device)
    if isinstance(data, np.ndarray):
        # PyTorch cannot create a pinned tensor directly from an ndarray.
        return to_device(torch.tensor(data, dtype=dtype, device="cpu"), device)
    return _staged(torch.tensor(data, dtype=dtype, pin_memory=True)).to(device, non_blocking=True)


def to_device(t: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """`t.to(device)` for a CPU tensor, without a host sync on CUDA (the values as made on the CPU, bit for bit)."""
    device = torch.device(device)
    if device.type != "cuda" or t.device.type != "cpu" or torch.compiler.is_compiling() or torch.jit.is_tracing():
        return t.to(device)
    if not t.is_pinned():
        t = torch.empty_like(t, pin_memory=True).copy_(t)  # `pin_memory()` refuses expanded and overlapping views
    return _staged(t).to(device, non_blocking=True)


def own_copy(t: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """`t`, or a copy of it if an asynchronous upload to `device` could still read `t` after the call (page-locked).

    The caller may write the next camera frame into that memory right away. PyTorch copies ordinary memory before
    `to` returns.
    """
    if torch.device(device).type == "cuda" and t.device.type == "cpu" and t.is_pinned():
        return torch.empty_like(t, pin_memory=True).copy_(t)
    return t


def to_host(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """`t.cpu()` of each tensor; CUDA tensors through pinned buffers, copied asynchronously and waited for once.

    The returned CPU tensors live in page-locked memory (back in PyTorch's caching host allocator when freed).
    """
    out = []
    wait = False
    for t in tensors:
        if t.device.type != "cuda":
            out.append(t.cpu())
            continue
        out.append(torch.empty(t.shape, dtype=t.dtype, pin_memory=True).copy_(t, non_blocking=True))
        wait = True
    if wait:
        torch.cuda.current_stream().synchronize()
    return tuple(out)
