"""A small per-model cache of CUDA graphs for launch-bound forwards (one graph per input-shape key).

Conventions (as the DINOv3 backbone): a shape is captured after `capture_after` eager calls (at least 1, so one-off
shapes never capture; default 1: on its second call. All calls for a key within its first inference request run
eagerly, even when one request repeats the same shape internally. Models with `cudnn_hacc.capture_after()` capture on
the 4th call, so a stream of new sizes seen 1-3 times captures nothing. A cache is full with `graphs` graphs, or with
`_MORE_GRAPHS` while the pool they share is below `_MORE_BYTES` and fewer than `graphs` of them are still being timed.
Then a graph unused for `stale` graph-sized calls makes room, else the new shape runs eagerly; a capture failure (OOM,
unsupported op) is logged as a warning, marks the shape eager for good and frees what the capture allocated before the
capture ends (required by the `cudaMallocAsync` allocator, see `free_captured`); a capture (failed or not) empties the
allocator cache once, after the lock is released; calls hold a per-cache lock and wait for the previous call's stream,
so threads / streams never read each other's static buffers; `release()` frees the pool on the device.
Under `CAPTURE_LOCK`, the cache is emptied before a separate warm-up, when the capture stream cannot reuse
the caller's cached blocks, and before capture, when the private pool cannot reuse those blocks or the warm-up's.
Either set would otherwise stay reserved beside the next allocations (aliked-lightglue's capture call:
3874 -> 2612 -> 1494 MiB peak reserved).

With the native allocator, runners without capture-time probes can use their preceding eager requests to warm
the shape. They try capturing directly and retry with a checked warm-up if the device or library needs it.
Every warm-up and capture runs on one shared stream per device (`capture_stream`, under `CAPTURE_LOCK`), and
kernels that overlap work on side streams take them from `side_stream`: cuBLAS keeps a 32 MB workspace per stream
for the life of the process, so a new stream per capture or per loaded model grew the memory by 32 MB each time.
Linux native capture and opt-in eager side slot 0 use separate nonblocking driver streams per CUDA context to
avoid initializing PyTorch's whole stream pool. Other side work and unavailable driver streams use the Torch pool.

On Linux the cache decides by measurement whether a shape gets a graph (`_Trial`): it times two eager calls, captures
only if the GPU was waiting for the host's launches, times the replays once the GPU clock has settled, and drops a
graph that saves too little or takes too much memory. The timing reads CUDA events at later calls and never waits for
the GPU. A call queued behind earlier ones hides the waits, so a "no" from such calls is checked again once a call
finds the GPU idle. So does another process on the GPU, which nothing here can see: "the GPU was busy" is checked again
now and then. When sizes keep changing, a graph dropped before it paid for its capture doubles the eager calls
needed before the next one.
"""

from __future__ import annotations

import abc
import contextlib
import contextvars
import ctypes
import functools
import gc
import logging
import math
import os
import sys
import threading
import time
import traceback
import warnings
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

from fastforks._core.kernels import _check, _libcuda, checked, trim_cuda_graph_pool
from fastforks._core.lazy import lazy
from fastforks._core.patch import weak_method
from fastforks._core.upload import capture_uploads
from fastforks.shared import sdpa

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Hashable

    import torch

    from fastforks._core.runner import Runner
else:
    torch = lazy("torch")


log = logging.getLogger("fastforks")
_REPLAY_COUNT: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar("replay_count", default=None)


@contextlib.contextmanager
def count_replays() -> Generator[list[int], None, None]:
    """Count the graph replays of the calls inside, including the first one after a capture."""
    count = [0]
    token = _REPLAY_COUNT.set(count)
    try:
        yield count
    finally:
        _REPLAY_COUNT.reset(token)


_FAILED = 256  # fixed: shapes remembered as not capturable
_LARGER = 2  # fixed: a new shape this many times larger than every held graph's input frees the graphs
_EAGER_RUNS = 2  # fixed: timed eager calls per shape; the faster one counts (the first may set things up)
_SETTLE_RUNS = 5  # fixed: untimed first replays: a power-limited GPU runs up to 25 % faster after a capture's pause
_REPLAY_RUNS = 3  # fixed: timed replays before a graph that saves too little is dropped
_LAUNCH_BOUND = 2.0  # fixed: an eager call of more GPU time than this many times its launch time hardly waited
_CHECK_AGAIN = 64  # fixed: eager calls after "the GPU was busy" until it is measured again (2 timed calls)
_WORTH = 0.95  # fixed: a replay slower than this share of the eager call is not worth a graph's memory
# fixed: on an AMD GPU, launching took more than this share of an eager call. Its time then follows the host, which
# needs twice as long in some processes and on older CPUs (HRNet 12 to 58 ms, its graph always 12): a graph that is not
# slower than the eager calls stays.
_HOST_BOUND_AMD = 0.8
_MORE_GRAPHS = 8  # fixed: a cache whose pool stays small keeps up to this many graphs (a server's batch sizes)
_MORE_BYTES = 256 << 20  # fixed: such a small pool; graphs share it, so a smaller batch hardly adds to a larger one's
_MEMORY_SHARE = 10  # fixed: a graph pool takes at most 1 / this of the device memory and leaves as much free
_PATIENCE = (4, 64)  # fixed: first and largest number of extra eager calls after a graph that did not pay off

# serialises the warm-ups + captures on the shared capture stream (reentrant: a captured forward may hold it again)
CAPTURE_LOCK = threading.RLock()
_EDGE_TILE = object()


class _Request:
    """One inference request. `idle`: the GPU had nothing left to do when it began, and no network has run since."""

    def __init__(self, *, idle: bool) -> None:
        self.idle = idle


_REQUEST: contextvars.ContextVar[object | None] = contextvars.ContextVar("cuda_graph_request", default=None)
_GRAPH_ADMISSION: contextvars.ContextVar[bool | None] = contextvars.ContextVar("cuda_graph_admission", default=None)
_NATIVE_CAPTURE: dict[tuple[int, int, int], torch.cuda.Stream | None] = {}  # PID, device, driver context ID
_NATIVE_SIDE: dict[tuple[int, int, int], torch.cuda.Stream | None] = {}
_NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING


@contextlib.contextmanager
def graph_request(*, allow_replay: bool | None = None) -> Generator[None]:
    """Group one inference request. An explicit denial remains in force inside nested requests."""
    request = None
    if _REQUEST.get() is None:  # asked here: the preprocessing keeps the GPU busy until the network starts
        measured = allow_replay is None and sys.platform == "linux" and torch.cuda.is_initialized()
        idle = measured and torch.cuda.current_stream().query()
        request = _REQUEST.set(_Request(idle=idle))
    admission = (
        _GRAPH_ADMISSION.set(allow_replay) if allow_replay is not None and _GRAPH_ADMISSION.get() is not False else None
    )
    try:
        yield
    finally:
        if admission is not None:
            _GRAPH_ADMISSION.reset(admission)
        if request is not None:
            _REQUEST.reset(request)


@contextlib.contextmanager
def graph_tile(*, complete: bool) -> Generator[None]:
    """Count complete tiles as separate calls without lifting the public request's replay policy.

    A smaller border tile runs eagerly and leaves the full tile's buffers in place for the next row.
    """
    token = _REQUEST.set(_Request(idle=False) if complete else _EDGE_TILE)
    try:
        yield
    finally:
        _REQUEST.reset(token)


def graph_replay_allowed() -> bool:
    """Whether this call may use CUDA graphs: on Linux only inside an inference request (`graph_request`)."""
    admission = _GRAPH_ADMISSION.get()
    if admission is None:
        return sys.platform != "linux" or _REQUEST.get() is not None
    return admission


def _starts_idle(device: torch.device, *, ask: bool) -> bool:
    """Whether this network call finds the GPU idle, so that its time includes each wait for the host.

    `ask`: also look at the stream, for a later network of the request (the caller may have read the first's output).
    """
    request = _REQUEST.get()
    if not isinstance(request, _Request):
        return False
    idle, request.idle = request.idle, False
    return ask and (idle or torch.cuda.current_stream(device).query())


def frozen_settings(runner: Runner) -> tuple[bool | str, ...] | str:
    """PyTorch's process-wide settings that a graph freezes, or the name of the one that forbids graphs."""
    cudnn, cuda = torch.backends.cudnn, torch.backends.cuda
    sdp = cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled(), cuda.math_sdp_enabled(), cuda.cudnn_sdp_enabled()
    changed = {
        "torch.use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch.backends.cudnn.enabled": not cudnn.enabled,
        "torch.backends.cudnn.deterministic": cudnn.deterministic and not runner.deterministic_cudnn,
        "torch.backends.cuda.matmul.allow_fp16_accumulation": cuda.matmul.allow_fp16_accumulation,
        "torch.backends.cuda.enable_*_sdp": not all(sdp),
        sdpa.ENV: os.getenv(sdpa.ENV, "auto").strip().lower() not in ("", "auto", "torch"),
    }
    if any(changed.values()):
        return next(name for name, on in changed.items() if on)
    try:
        return cudnn.allow_tf32, torch.get_float32_matmul_precision()
    except RuntimeError:  # the legacy getters are off once backend-specific precision modes differ
        return "torch.backends.*.fp32_precision"


if TYPE_CHECKING:

    class _Graph(torch.cuda.CUDAGraph):
        uploads: list[torch.Tensor]


@functools.cache
def _graph_class() -> type[_Graph]:
    class _Graph(torch.cuda.CUDAGraph):
        """A CUDA graph that keeps borrowed tensors alive while its replays use their addresses."""

        uploads: list[torch.Tensor]

    return cast("Any", _Graph)  # defined at first use: importing this module does not import torch


@functools.cache
def _stream(index: int, _slot: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(index)


def _index(device: torch.device | str) -> int:
    index = torch.device(device).index
    return torch.cuda.current_device() if index is None else index


def _current_context(lib: ctypes.CDLL) -> ctypes.c_void_p:
    context = ctypes.c_void_p()
    _check(lib.cuCtxGetCurrent(ctypes.byref(context)), "cuCtxGetCurrent")
    return context


def _new_native_stream(lib: ctypes.CDLL, index: int, context: ctypes.c_void_p) -> torch.cuda.Stream:
    active, requested = ctypes.c_int(), ctypes.c_int()
    _check(lib.cuCtxGetDevice(ctypes.byref(active)), "cuCtxGetDevice")
    _check(lib.cuDeviceGet(ctypes.byref(requested), index), "cuDeviceGet")
    if active.value != requested.value:
        msg = "The current CUDA context is on a different device"
        raise RuntimeError(msg)
    handle = ctypes.c_void_p()
    _check(lib.cuStreamCreate(ctypes.byref(handle), _NON_BLOCKING), "cuStreamCreate")
    if handle.value is None:
        msg = "cuStreamCreate returned no stream"
        raise RuntimeError(msg)
    try:
        stream = torch.cuda.ExternalStream(handle.value, device=index)
        current = _current_context(lib)
    except BaseException:
        # No work was submitted. If a different context is current, its driver must not destroy the handle.
        with contextlib.suppress(AttributeError, OSError, RuntimeError):
            if handle.value and _current_context(lib).value == context.value:
                _check(lib.cuStreamDestroy_v2(handle), "cuStreamDestroy_v2")
        raise
    if current.value != context.value:
        msg = "The CUDA context changed while wrapping its stream"
        raise RuntimeError(msg)
    return stream


def _native_or_pooled(index: int, slot: int) -> torch.cuda.Stream:
    if sys.platform != "linux" or torch.cuda.get_allocator_backend() != "native":
        return _stream(index, slot)
    cached = _NATIVE_CAPTURE if slot == -1 else _NATIVE_SIDE
    key = None
    with CAPTURE_LOCK, torch.cuda.device(index):
        try:
            lib = _libcuda()
            context = _current_context(lib)
            if context.value is None:
                # A standalone caller can ask for the stream before PyTorch has materialized its CUDA context.
                torch.empty(1, device=torch.device("cuda", index))
                context = _current_context(lib)
            if context.value is None:
                return _stream(index, slot)
            identity = ctypes.c_uint64()
            _check(lib.cuCtxGetId(context, ctypes.byref(identity)), "cuCtxGetId")
            key = (os.getpid(), index, identity.value)
            if key not in cached:
                # ExternalStream does not own the handle. CUDA owns it through context teardown, so it survives
                # every graph, allocator event and cuBLAS workspace that may still refer to it.
                cached[key] = _new_native_stream(lib, index, context)
            stream = cached[key]
            if stream is not None:
                return stream
        except (AttributeError, OSError, RuntimeError) as e:
            if key is not None:
                cached[key] = None
            log.debug("Using a pooled CUDA stream for slot %s: %s", slot, e)
        return _stream(index, slot)


def capture_stream(device: torch.device | str) -> torch.cuda.Stream:
    """The stream of every graph warm-up and capture on `device` (hold `CAPTURE_LOCK` while using it)."""
    return _native_or_pooled(_index(device), -1)


def side_stream(device: torch.device | str, i: int = 0, *, driver_owned: bool = False) -> torch.cuda.Stream:
    """Shared side stream `i` of `device`; callers order it both ways.

    `driver_owned` opts slot 0 into a Linux native CUDA stream when available.
    """
    index = _index(device)
    return _native_or_pooled(index, i) if driver_owned and i == 0 else _stream(index, i)


def empty_graph_cache(device: torch.device, *, released: bool) -> None:
    """Empty the allocator cache and trim unused driver graph memory after releasing a graph."""
    torch.cuda.empty_cache()
    if released and torch.cuda.get_allocator_backend() == "cudaMallocAsync":
        # CUDA keeps memory nodes in a separate device pool, even after the graphs are destroyed.
        trim_cuda_graph_pool(_index(device))


def free_captured(e: BaseException, *, collect: bool = True) -> None:
    """Free, while the capture is still open, what a forward that raised during capture allocated.

    The tensors live on in the frames of the exception's traceback, the cuBLAS workspace in the handle pool. Freed after
    `capture_end`, they would be frees of captured allocations of a graph that never ran: the native allocator returns
    them to the graph's private pool, but `cudaMallocAsync` (ComfyUI's default allocator) calls `cudaFreeAsync` on
    memory that was never mapped, which fails in a tensor destructor and aborts the process. Freed now, they are frees
    in the graph, which is then discarded.
    """
    seen: set[int] = set()
    err: BaseException | None = e
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        traceback.clear_frames(err.__traceback__)  # skips the frames still running (this one and its callers)
        err = err.__cause__ or err.__context__
    if collect:
        gc.collect()  # tensors in reference cycles of the cleared frames
    torch._C._cuda_clearCublasWorkspaces()  # noqa: SLF001 - no public API; a workspace allocated during the capture


_CAPTURE_ERROR = "operation failed due to a previous error during capture"


def _clear_capture_error(device: torch.device, pool: Any) -> None:  # noqa: ANN401 - PyTorch's pool handle
    """Take the errors that a capture into `pool` which the driver refused leaves behind (on the capture's stream).

    On Windows the next kernel launch, whoever makes it, raises `_CAPTURE_ERROR` once and does not run; synchronizing
    or emptying the cache does not clear it. Any other error is not ours and raises.
    Everywhere PyTorch still believes in the capture: its allocator keeps the pool, and `empty_cache` leaves memory of
    others reserved too. And each `torch.rand` of the process would raise "Offset increment outside graph capture",
    until the end of a capture that works.
    """
    with contextlib.suppress(RuntimeError):  # raises if the capture did end, so that the allocator knows
        torch._C._cuda_endAllocateToPool(_index(device), pool)  # noqa: SLF001 - no public API
        torch._C._cuda_releasePool(_index(device), pool)  # noqa: SLF001 - else done by the graph's destructor
    if sys.platform == "win32":
        try:
            torch.zeros(1, device=device)
        except RuntimeError as e:
            if _CAPTURE_ERROR not in str(e):
                raise
            log.debug("Cleared the error of the failed CUDA graph capture")
    x = torch.zeros(1, device=device)
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        x.zero_()  # PyTorch warns of an empty graph
    finally:
        graph.capture_end()


def _copy(out: Any) -> Any:  # noqa: ANN401 - a tensor or a list / tuple / dict of them
    """Fresh copies of a graph's output, in the same structure."""
    # fixed feature grid dimensions are part of the captured shape
    if out is None or type(out) is int:  # exact type: not a module
        return out
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, dict):
        return {k: _copy(v) for k, v in out.items()}
    return type(out)(_copy(v) for v in out)


class _Trial:
    """What a cache measured about one input shape: is a CUDA graph worth it? Kept when the graph is dropped."""

    def __init__(self, *, only_idle: bool = False) -> None:
        self.graph: bool | None = None  # the verdict; None: not decided yet
        self.only_idle = only_idle  # times only calls that find the GPU idle
        self.queued = False  # timed a call queued behind earlier work, which hides waits for the host
        self.waits = -1  # eager calls until a "no" is checked again; -1: it is final
        self.host = self.eager = self.replay = math.inf  # ms: launching an eager call, its GPU time, a replay's
        self.eager_runs = self.replay_runs = 0
        self.cost = 0.0  # ms of the capture, to be earned back
        self.replays = 0  # since the capture
        self._pending: tuple[torch.cuda.Event, float, torch.cuda.Event, bool] | None = None

    def times(self, *, idle: bool) -> bool:
        """Whether to time a call now: the last timed one is done, and this one shows what it should."""
        return self._pending is None and (idle or not self.only_idle)

    def time(self, call: Callable[[], Any], stream: torch.cuda.Stream, *, replay: bool, idle: bool) -> Any:  # noqa: ANN401
        """`call()` between two events on `stream`; `read` picks the times up at a later call."""
        self.queued |= not idle
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        t = time.perf_counter()
        out = call()
        host = 1e3 * (time.perf_counter() - t)
        end.record(stream)
        self._pending = (start, host, end, replay)
        return out

    def play(self, replay: Callable[[], None], stream: torch.cuda.Stream, *, idle: bool) -> Callable[[], None]:
        """Count a replay; the call to make for it, timed once the clock has settled and until there is a verdict."""
        self.replays += 1
        if self.graph is None and self.replays > _SETTLE_RUNS and self.times(idle=idle):
            return functools.partial(self.time, replay, stream, replay=True, idle=idle)
        return replay

    def read(self) -> None:
        """Take in the last timed call if the GPU has finished it, and decide once there are enough."""
        if self._pending is None or not self._pending[2].query():
            return
        (start, host, end, replay), self._pending = self._pending, None
        gpu = start.elapsed_time(end)
        if replay:
            self.replay_runs += 1
            self.replay = min(self.replay, gpu)
            if self.replay <= self.worth() * self.eager:
                self.graph = True
            elif self.replay_runs >= _REPLAY_RUNS:
                self.graph = False
            return
        self.eager_runs += 1
        if gpu < self.eager:
            self.eager, self.host = gpu, host
        if self.eager_runs >= _EAGER_RUNS and self.eager > _LAUNCH_BOUND * self.host:
            self.graph = False  # the GPU was busy all along: a graph would only cost memory
            self.waits = _CHECK_AGAIN  # unless it was another process that kept it busy

    def worth(self) -> float:
        """The share of the eager call's time below which a replay is worth its graph's memory."""
        return 1.0 if torch.version.hip and self.host > _HOST_BOUND_AMD * self.eager else _WORTH

    def settled(self, *, idle: bool) -> bool:
        """Whether the verdict is "no graph" and holds for this call; asked once per call."""
        if self.graph is not False or (self.queued and idle):
            return False
        if self.waits > 0:
            self.waits -= 1
        return self.waits != 0

    def paid_off(self) -> bool:
        """The replays since the capture saved more time than the capture took."""
        return self.replays * (self.eager - self.replay) >= self.cost


def _fits(pool: int, device: torch.device) -> bool:
    """Whether a graph pool of this size leaves the device enough memory for everything else."""
    free, total = torch.cuda.mem_get_info(device)
    room = total // _MEMORY_SHARE
    # an integrated GPU shares the system memory, where free leaves out what the file cache can give back
    return pool <= room and (free >= room or torch.cuda.get_device_properties(device).is_integrated)


class GraphCache:
    """Replays `forward(*static inputs)` from a CUDA graph per key (see the module docstring).

    `forward` returns a tensor or nested lists, tuples and dicts of optional tensors.
    `run` returns the same structure with fresh copies.
    """

    def __init__(  # noqa: PLR0913 - cache sizing, reuse and capture policy
        self,
        forward: Callable[..., Any],
        *,
        graphs: int = 2,
        stale: int = 64,
        seen: int = 64,
        capture_after: int = 1,
        share_inputs: tuple[int, ...] = (),
        capture_warmup: bool | Callable[..., bool] = True,
        measure: bool = True,
    ) -> None:
        """Capture after `capture_after` eager calls and retain `graphs` graphs, more while their pool is small.

        Input positions in `share_inputs` reuse matching static buffers across keys. All warm-ups, replays and
        output copies on this cache are ordered, including when successive calls use different CUDA streams.
        Disable `capture_warmup` only if the preceding eager calls prepare the runner for capture and replay does
        not depend on checks of the capture input. A predicate can request the warm-up for an unprepared input.
        The async allocator always uses a warm-up.
        `measure=False` captures every repeated shape without timing it: for a `forward` that updates its inputs in
        place, which only the capture may run, or whose caller needs the graph to stay.
        """
        self._share_inputs = share_inputs
        self._forward = weak_method(forward)
        self._capture_after = max(1, capture_after)  # one-off shapes never capture
        self._capture_warmup = weak_method(capture_warmup) if callable(capture_warmup) else capture_warmup
        self._max, self._stale, self._seen_max = graphs, stale, seen
        # key -> (graph, static inputs, static output)
        self.graphs: dict[Hashable, tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], Any]] = {}
        self._used: dict[Hashable, int] = {}
        self._seen: OrderedDict[Hashable, tuple[int, object | None]] = OrderedDict()  # eager calls, first request
        self._failed: OrderedDict[Hashable, None] = OrderedDict()
        self._measure = measure
        self._trials: OrderedDict[Hashable, _Trial] = OrderedDict()
        self._patience = 0  # extra eager calls before a capture, after graphs that did not pay off
        self._calls = 0
        self._pool: Any = None
        self._pool_bytes = 0
        self._pool_device: torch.device | None = None
        self._stream: torch.cuda.Stream | None = None
        self._lock = threading.Lock()

    def rejected(self, key: Hashable) -> bool:
        """Whether timing settled that `key` runs eagerly: a runner with a cheaper path without a graph takes it."""
        trial = self._trials.get(key)
        return trial is not None and trial.graph is False and not trial.queued

    def run(  # noqa: C901 - admission and the replay/cache lifecycle are ordered together
        self,
        key: Hashable,
        *inputs: torch.Tensor,
        post: Callable[[Any], Any] | None = None,
        before_replay: Callable[[tuple[torch.Tensor, ...]], None] | None = None,
    ) -> Any:  # noqa: ANN401 - the output structure is chosen by the captured forward
        """The output (fresh tensors) from the graph of `key`, or None: the caller runs eagerly.

        `post(static output)` replaces the copy when it returns new tensors anyway (e.g. a dtype conversion).
        `before_replay(static inputs)` can reset persistent state after the preceding replay is ordered.
        """
        known = self._trials.get(key)
        ask = known is None or known.graph is None or known.queued or known.waits == 1
        idle = _starts_idle(inputs[0].device, ask=ask and self._measure and sys.platform == "linux")
        if self._runs_eagerly(key, inputs[0], idle=idle):
            return None
        failed = captured = False
        released: torch.device | None = None
        result = None
        with self._lock:
            cur = torch.cuda.current_stream(inputs[0].device)
            if self._stream is not None and self._stream != cur:
                cur.wait_stream(self._stream)  # the previous call's replay + copy-out are ordered before ours
            self._stream = cur
            self._calls += 1
            trial = self._trial(key, idle=idle)
            entry = self.graphs.get(key)
            if entry is None and self.graphs and self._much_larger(inputs[0]):
                released = self._pool_device
                self._free_graphs()  # a GPU-bound shape: the small shapes' pools only cost memory next to it
            undecided = trial is None or trial.graph is not False
            if entry is None and undecided and key not in self._failed and self._due(key):
                if trial is not None and trial.eager_runs < _EAGER_RUNS:
                    if trial.times(idle=idle):  # else the caller runs this one eagerly
                        out = trial.time(lambda: self._forward(*inputs), cur, replay=False, idle=idle)
                        result = out if post is None else post(out)
                        del out
                else:
                    had_graphs = bool(self.graphs)
                    entry, failed = self._add(key, inputs, trial)
                    captured = entry is not None
                    if failed and had_graphs and not self.graphs:
                        released, self._pool_device = self._pool_device, None
            if entry is not None and trial is not None and trial.graph is False:
                # The replays saved too little or the pool is too large. The graphs share it: only without any of
                # them does its memory go back.
                entry, released = None, self._pool_device
                self._free_graphs()
            if entry is not None:
                self._used[key] = self._calls
                play = entry[0].replay if trial is None else trial.play(entry[0].replay, cur, idle=idle)
                result = self._replay(entry, inputs, post, before_replay, play)
                del entry  # give release() sole ownership of the cached tensors before it can take the lock
        if failed or captured or released is not None:
            # outside the lock: the partial pool of a failed capture, or the blocks the eager calls and the capture
            # warm-up cached (the warm-up's on the capture stream, which the caller's stream never reuses): replays
            # allocate nothing, so these blocks only doubled the reserved memory (igev++ 1454 -> 720 MiB)
            empty_graph_cache(released or inputs[0].device, released=released is not None)
        return result

    def _runs_eagerly(self, key: Hashable, first: torch.Tensor, *, idle: bool) -> bool:
        """Whether no graph is allowed or worth it here: such a call takes no lock and orders no streams."""
        if not graph_replay_allowed():
            if sys.platform == "linux" and self.graphs:
                self._release_for_large_input(key, first)
            return True
        judged = None if self.graphs or _GRAPH_ADMISSION.get() is not None else self._trials.get(key)
        return judged is not None and judged.settled(idle=idle)

    def _replay(
        self,
        entry: tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], Any],
        inputs: tuple[torch.Tensor, ...],
        post: Callable[[Any], Any] | None,
        before_replay: Callable[[tuple[torch.Tensor, ...]], None] | None,
        play: Callable[[], None],
    ) -> Any:  # noqa: ANN401 - the output structure is chosen by the captured forward
        _, static, out = entry
        for static_input, input_tensor in zip(static, inputs, strict=True):
            if static_input is not input_tensor:
                static_input.copy_(input_tensor)
        if before_replay is not None:
            before_replay(static)
        play()
        if (count := _REPLAY_COUNT.get()) is not None:
            count[0] += 1
        return _copy(out) if post is None else post(out)

    def measures(self) -> bool:
        """Whether timing decides which shapes get a graph; else every repeated one does (Windows, forced admission)."""
        return self._measure and sys.platform == "linux" and _GRAPH_ADMISSION.get() is None

    def _trial(self, key: Hashable, *, idle: bool) -> _Trial | None:
        """The measurements of `key`, or None where nothing is measured.

        A shape judged by queued calls (a warm-up loop, say) gets a second trial once a call finds the GPU idle, one
        that found the GPU busy after `_CHECK_AGAIN` calls.
        """
        if not self.measures():
            return None
        trial = self._trials.get(key)
        if trial is None or (trial.graph is False and not trial.settled(idle=idle)):
            trial = self._trials[key] = _Trial(only_idle=trial is not None)
        self._trials.move_to_end(key)
        if len(self._trials) > _FAILED:
            self._trials.popitem(last=False)
        if trial.graph is None:
            trial.read()
        return trial

    def static_inputs(self, key: Hashable) -> tuple[torch.Tensor, ...] | None:
        """The static input buffers of `key`'s graph (None: no graph).

        A forward that writes a recurrent state into its own static inputs (in place, at the end) lets the caller pass
        these back on the next call: copying a tensor onto itself launches nothing, so the state never moves.
        """
        entry = self.graphs.get(key) if graph_replay_allowed() else None
        return None if entry is None else entry[1]

    def defer_first_request(self, key: Hashable) -> bool:
        """Record a first-request eager call before the caller prepares graph-only inputs."""
        if not graph_replay_allowed():
            return True
        request = _REQUEST.get()
        if request is None:
            return False
        with self._lock:
            n, first = self._seen.get(key, (0, request))
            if key in self.graphs or first is not request:
                return False
            self._calls += 1
            self._remember(key, n + 1, first)
            return True

    def _remember(self, key: Hashable, calls: int, first: object | None) -> None:
        self._seen[key] = (calls, first)
        self._seen.move_to_end(key)
        if len(self._seen) > self._seen_max:
            self._seen.popitem(last=False)

    def _due(self, key: Hashable) -> bool:
        """Whether `key` has had its eager calls; if not, count this one."""
        request = _REQUEST.get()
        n, first = self._seen.get(key, (0, request))
        if n < self._capture_after + self._patience or (request is not None and request is first):
            self._remember(key, n + 1, first)
            return False
        self._remember(key, n, first)
        return True

    def _add(self, key: Hashable, inputs: tuple[torch.Tensor, ...], trial: _Trial | None) -> tuple[Any, bool]:
        """Capture `key`: `(entry or None, capture failed)`."""
        if trial is not None and not _fits(0, inputs[0].device):
            trial.graph, trial.queued = False, True  # the device is full: ask again at a later idle call
            return None, False
        if len(self.graphs) >= self._max and not self._takes_more() and not self._evict():
            return None, False
        del self._seen[key]
        start = time.perf_counter()
        try:
            entry, pool = self._capture(inputs)
        except Exception as e:  # noqa: BLE001 - OOM / unsupported op during capture: this shape stays eager
            log.warning("CUDA graph capture failed, this input shape runs eagerly: %s: %s", type(e).__name__, e)
            self._failed[key] = None
            if len(self._failed) > _FAILED:
                self._failed.popitem(last=False)
            return None, True
        if trial is not None:
            trial.cost, trial.replays = 1e3 * (time.perf_counter() - start), 0
            if not _fits(pool, inputs[0].device):
                trial.graph = trial.queued = False  # final, whatever the timing
        self.graphs[key] = entry
        self._pool_bytes += pool
        return entry, False

    def _takes_more(self) -> bool:
        """Whether another graph beyond `graphs` costs little memory (`cudaMallocAsync` does not report its pools)."""
        small = len(self.graphs) < _MORE_GRAPHS and self._pool_bytes < _MORE_BYTES
        # graphs still being timed may turn out useless: no more of them at once than without the extra room
        held = [self._trials.get(key) for key in self.graphs]
        proven = sum(trial is not None and trial.graph is None for trial in held) < self._max
        return small and proven and self._measure and torch.cuda.get_allocator_backend() == "native"

    def _static_input(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if i in self._share_inputs:
            for _, static, _ in self.graphs.values():
                if i < len(static):
                    other = static[i]
                    if (other.device, other.dtype, other.shape, other.stride()) == (
                        x.device,
                        x.dtype,
                        x.shape,
                        x.stride(),
                    ):
                        return other.copy_(x)
        return x.clone()

    def _capture(self, inputs: tuple[torch.Tensor, ...]) -> tuple[tuple[Any, tuple[torch.Tensor, ...], Any], int]:
        """`((graph, static inputs, static output), bytes its pool grew by)`."""
        # With cudaMallocAsync, freeing live allocations after an invalidated capture can abort the process.
        if torch.cuda.get_allocator_backend() == "native":
            warmup = self._capture_warmup
            if not (warmup(*inputs) if callable(warmup) else warmup):
                try:
                    return self._capture_once(inputs, warmup=False)
                except Exception as e:  # noqa: BLE001 - a library may still need a forward on the capture stream
                    log.debug("Retrying CUDA graph capture with a warm-up: %s: %s", type(e).__name__, e)
        return self._capture_once(inputs, warmup=True)

    def _capture_once(
        self, inputs: tuple[torch.Tensor, ...], *, warmup: bool
    ) -> tuple[tuple[Any, tuple[torch.Tensor, ...], Any], int]:
        device = inputs[0].device
        static = tuple(self._static_input(i, x) for i, x in enumerate(inputs))
        cur = torch.cuda.current_stream(device)
        side = capture_stream(device)
        graph = _graph_class()()
        with CAPTURE_LOCK, torch.cuda.stream(side):
            side.wait_stream(cur)
            try:
                if warmup:
                    # The warm-up cannot reuse the blocks cached by earlier requests on the caller's stream.
                    torch.cuda.empty_cache()
                    checked(self._forward, *static)  # lazy inits, workspaces, overflow checks
            finally:
                # Order workspace release after the caller's work, including any partially completed warm-up.
                side.synchronize()
            # Give each capture its own cuBLAS workspace. The async allocator warns when the workspace from an
            # earlier capture is freed here. Its allocation node restores it on the next replay.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Attempting uncaptured free of a captured allocation with address",
                    category=UserWarning,
                )
                torch._C._cuda_clearCublasWorkspaces()  # noqa: SLF001 - no public API
            torch.cuda.empty_cache()  # the warm-up's cached blocks: the capture's pool cannot reuse them
            reserved = torch.cuda.memory_reserved(device)
            collect_in_capture = torch.cuda.get_allocator_backend() != "native"
            collect_after_capture = False
            failed = True
            pool = self._pool or torch.cuda.graph_pool_handle()
            graph.capture_begin(pool, capture_error_mode="thread_local")
            try:
                with capture_uploads() as graph.uploads:  # replays read these externally owned tensors again
                    out = self._forward(*static)
                failed = False
            except BaseException as e:
                collect_after_capture = not collect_in_capture
                free_captured(e, collect=collect_in_capture)
                raise
            finally:
                try:
                    graph.capture_end()  # raises too if the driver refused an operation
                except BaseException:
                    failed = True
                    raise
                finally:
                    if collect_after_capture:
                        # Native allocations from cycles can be freed once capture has ended. Collecting sooner
                        # can destroy a different graph, whose driver reset is prohibited while capturing.
                        gc.collect()
                    if failed:
                        _clear_capture_error(device, pool)
        cur.wait_stream(side)
        self._pool = graph.pool()
        self._pool_device = device
        return (graph, static, out), torch.cuda.memory_reserved(device) - reserved

    def _much_larger(self, x: torch.Tensor) -> bool:
        """`x` has at least `_LARGER` x the elements of the first input of every held graph."""
        return all(x.numel() >= _LARGER * static[0].numel() for _, static, _ in self.graphs.values())

    def _release_for_large_input(self, key: Hashable, image: torch.Tensor) -> None:
        """A large request without graphs can reclaim the pools of earlier requests' graphs."""
        with self._lock:
            if not self.graphs or key in self.graphs or not self._much_larger(image):
                return
            device = self._pool_device
            self._free_graphs()
        if device is not None:
            empty_graph_cache(device, released=True)

    def _free_graphs(self) -> None:
        """Drop every graph (the caller's `empty_cache` frees their pool, outside the lock); they capture again.

        The calls of other shapes stay counted: else a small and a much larger shape in turn would never both get one.
        """
        if self.graphs and self._stream is not None:
            self._stream.synchronize()  # the last replay + copy-out are done: the buffers may go
        for key in self.graphs:
            self._account(key)
        self.graphs.clear()
        self._used.clear()
        self._pool, self._pool_bytes = None, 0
        self._pool_device = None

    def _account(self, key: Hashable) -> None:
        """Before `key`'s graph goes: wait longer for the next capture, of any shape, if this one did not pay off."""
        trial = self._trials.get(key)
        if trial is not None:
            first, most = _PATIENCE
            self._patience = 0 if trial.paid_off() else min(most, max(first, 2 * self._patience))

    def _evict(self) -> bool:
        """Drop the least recently used graph if it is stale; False: the cache is busy, run eagerly."""
        old = min(self._used, key=self._used.__getitem__)
        if self._calls - self._used[old] < self._stale:
            return False
        self._account(old)
        if self._stream is not None:
            self._stream.synchronize()  # the last replay + copy-out are done: the buffers may go
        del self.graphs[old], self._used[old]
        if not self.graphs:
            self._pool, self._pool_bytes = None, 0
        return True

    def release(self, *, forget: bool = True) -> None:
        """Drop every graph and return its unused pool memory to the device.

        `forget=False` keeps what was measured about each shape: another shape takes the memory for now.
        """
        with self._lock:
            device = self._pool_device
            self._free_graphs()
            self._seen.clear()
            if forget:
                self._trials.clear()
                self._patience = 0
        # a dropped graph pool is only freed by the next empty_cache; without a capture since the last release there is
        # none, and an empty_cache would only make the next eager call allocate again (PP-OCRv5 mobile 1080 x 1920,
        # releasing its recogniser graphs on every large page: 176 -> 163 ms, paired in one process)
        if device is not None:
            empty_graph_cache(device, released=True)


def plan_graphs(forward: Callable[..., Any], capture_after: int, *, enabled: bool) -> GraphCache | None:
    """One graph for a forward that its `capture_after` eager calls warm up; None if disabled."""
    return GraphCache(forward, graphs=1, capture_after=capture_after, capture_warmup=False) if enabled else None


_Output = TypeVar("_Output")


class SmallShapeGraphs(Generic[_Output]):
    """A kernels forward that replays a `GraphCache` graph where that is faster and runs eagerly otherwise.

    On Linux the cache times each shape itself (`GraphCache.measures`). Elsewhere a graph is for small inputs only:
    `batch x H x W` of the first input (or `size(*inputs)`) <= `pixels` (launch-bound: the host issues the kernels
    slower than the GPU runs them). Larger inputs are GPU-bound, where a graph's pool would only cost memory: such an
    input first frees the graphs of earlier small shapes (they capture again when a shape repeats).
    `enabled=False` (option `cuda_graphs = false`) keeps every call eager; `release()` frees the graphs and their pool.
    """

    def __init__(  # noqa: PLR0913 - the cache policy
        self,
        forward: Callable[..., _Output],
        *,
        pixels: int,
        graphs: int = 2,
        enabled: bool = True,
        capture_after: int = 1,
        size: Callable[..., int] | None = None,
        one_shape: bool = False,
        capture_warmup: bool | Callable[..., bool] = True,
    ) -> None:
        """`forward(*tensors) -> Tensor`; at most `graphs` shapes keep a graph (see `GraphCache`).

        `size(*inputs)` replaces `batch x H x W` of the first input as the size compared with `pixels` (a forward
        that resizes its input inside: the network size; `sys.maxsize`: never a graph).
        `one_shape` captures only consecutive requests of one signature and releases it before running another.
        Use it when the forward replaces size-dependent buffers a graph may read or to limit overlapping allocations.
        `capture_warmup` controls whether the native allocator runs a separate forward before the first capture
        attempt. A predicate receives the input tensors at capture time.
        """
        self.forward = weak_method(forward)
        self.pixels = pixels
        self.size = weak_method(size) if size is not None else None
        self.one_shape = one_shape
        self._last_key: Hashable | None = None
        self.cache = (
            GraphCache(
                forward, graphs=1 if one_shape else graphs, capture_after=capture_after, capture_warmup=capture_warmup
            )
            if enabled
            else None
        )

    def __call__(self, *inputs: torch.Tensor) -> _Output:
        """`forward(*inputs)`, from a graph when the input is small, CUDA and its shape repeats."""
        x = inputs[0]
        cache = self.cache
        if cache is None or not x.is_cuda or _REQUEST.get() is _EDGE_TILE:
            return self.forward(*inputs)
        allowed = graph_replay_allowed()
        if not allowed and not cache.graphs:
            return self.forward(*inputs)
        key = None
        size = self._size(*inputs)
        if size <= self.pixels or (cache.measures() and size < sys.maxsize):
            if self.one_shape:
                key = (x.device, tuple((t.dtype, t.shape, t.stride()) for t in inputs))
            else:
                key = (x.device, tuple((t.dtype, tuple(t.shape)) for t in inputs))
        if self.one_shape and self._last_key != key:
            if self._last_key is not None:
                cache.release(forget=False)
            self._last_key = key if allowed else None
        elif key is None and cache.graphs:
            # A large eager forward can reuse memory freed from a held small graph.
            cache.release(forget=False)
        if key is not None:
            out = cache.run(key, *inputs)
            if out is not None:
                return out
        return self.forward(*inputs)

    def _size(self, *inputs: torch.Tensor) -> int:
        x = inputs[0]
        return self.size(*inputs) if self.size else x.shape[0] * x.shape[-2] * x.shape[-1]

    def release(self) -> None:
        """Free the graphs and their memory pool (no-op when graphs are off)."""
        if self.cache is not None:
            self.cache.release()


class TunableImageStage(abc.ABC, Generic[_Output]):
    """A runner whose fixed-resolution image stage can replay a CUDA graph on Linux.

    Implement `_forward_crop` and pass the transformed input to `_net`. Keep preprocessing, dynamic
    decisions and output formatting outside this stage. Only one graph is retained per instance.
    """

    _max_graph_pixels = 1024**2
    _graphs: SmallShapeGraphs[_Output] | None = None

    @abc.abstractmethod
    def _forward_crop(self, image: torch.Tensor, /) -> _Output:
        """Compute the fixed-resolution network output from the transformed image."""

    def _stage_pixels(self, image: torch.Tensor, /) -> int:
        return image.shape[0] * image.shape[-2] * image.shape[-1]

    def _make_graphs(self) -> SmallShapeGraphs[_Output]:
        return SmallShapeGraphs(
            self._forward_crop,
            pixels=self._max_graph_pixels,
            one_shape=True,
            capture_warmup=False,
            size=self._stage_pixels,
        )

    def _net(self, x: torch.Tensor) -> _Output:
        if sys.platform != "linux" or torch.compiler.is_compiling() or not x.is_cuda:
            return self._forward_crop(x)
        if self._graphs is None:
            if not graph_replay_allowed():
                return self._forward_crop(x)
            self._graphs = self._make_graphs()
        return self._graphs(x)


class TunableImageGraph(TunableImageStage["torch.Tensor"]):
    """Keep the original warm-up and cache policy for fixed classifier and matting crops."""

    def _make_graphs(self) -> SmallShapeGraphs[torch.Tensor]:
        return SmallShapeGraphs(self._forward_crop, pixels=1024**2, graphs=1)


_Net = TypeVar("_Net", bound="torch.nn.Module")


class TunableUpscaler(TunableImageStage["torch.Tensor"], Generic[_Net]):
    """Bound replay to one small padded patch. Keep the runner's layout and accumulation policy."""

    net: _Net
    _capture_after = 1

    def _forward_crop(self, image: torch.Tensor, /) -> torch.Tensor:
        return self.net(image)

    def _make_graphs(self) -> SmallShapeGraphs[torch.Tensor]:
        # A 256 x 256 patch already produces a megapixel at 4x. Avoid retaining larger graph pools.
        return SmallShapeGraphs(
            self._forward_crop, pixels=256**2, one_shape=True, capture_after=self._capture_after, capture_warmup=False
        )


class TunablePairStage(abc.ABC, Generic[_Output]):
    """A runner whose network on a pair of padded images can replay a CUDA graph on Linux.

    Size the guard on the actual network inputs after any upscaling. Keep one shape and leave
    stateful adjacent-frame processing and export eager.
    """

    _pair_graphs: SmallShapeGraphs[_Output] | None = None

    def _pair_pixels(self, image1: torch.Tensor, _image2: torch.Tensor, /) -> int:
        return image1.shape[0] * image1.shape[-2] * image1.shape[-1]

    @abc.abstractmethod
    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor, /) -> _Output:
        """Run the stateless network on a padded pair."""

    def _run_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> _Output:
        """Run the pair with optional replay."""
        if sys.platform != "linux" or torch.compiler.is_compiling() or not image1.is_cuda:
            return self._forward_pair(image1, image2)
        if self._pair_graphs is None:
            if not graph_replay_allowed():
                return self._forward_pair(image1, image2)
            self._pair_graphs = SmallShapeGraphs(
                self._forward_pair, pixels=1024**2, one_shape=True, capture_warmup=False, size=self._pair_pixels
            )
        return self._pair_graphs(image1, image2)


class TunablePairGraph(TunablePairStage["dict[str, torch.Tensor]"]):
    """Preserve optical flow runner argument names on the shared pair path."""

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run an independent pair with optional replay."""
        return self._run_pair(image1, image2)


class TunableStereoGraph(TunablePairStage["dict[str, torch.Tensor]"]):
    """Preserve stereo runner argument names on the shared pair path."""

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run an ordered stereo pair with optional replay."""
        return self._run_pair(left, right)


@functools.cache
def _captured_module() -> type[CapturedModule]:
    class CapturedModule(torch.nn.Module):
        """A dense inference submodule with a bounded per-shape CUDA graph cache."""

        def __init__(self, network: torch.nn.Module, *, pixels: int) -> None:
            """Keep the underlying module registered so its parameters remain visible."""
            super().__init__()
            self.network = network
            self.graphs = SmallShapeGraphs(network, pixels=pixels)

        def forward(self, *inputs: torch.Tensor) -> Any:  # noqa: ANN401 - preserve tensor or tuple module outputs
            """Replay the complete dense output for a recurring shape."""
            return self.graphs(*inputs)

    return cast("Any", CapturedModule)


if TYPE_CHECKING:

    class CapturedModule(torch.nn.Module):  # noqa: D101 - the class `_captured_module` makes
        network: torch.nn.Module
        graphs: SmallShapeGraphs[Any]

        def __init__(self, network: torch.nn.Module, *, pixels: int) -> None: ...  # noqa: D107

else:

    def __getattr__(name: str) -> object:
        """`CapturedModule` (it subclasses `torch.nn.Module`: made at its first use)."""
        if name == "CapturedModule":
            return _captured_module()
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
