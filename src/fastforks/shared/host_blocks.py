"""Streamed transformer blocks: one page-locked host buffer, uploaded one block ahead into two device buffers.

All blocks live in the host buffer; each is uploaded into one of two fixed device buffers (ping-pong) on a side stream
while the current block computes. `keep` holds some blocks on the device instead (uploaded once), where the transfers
outlast the computation.

Each block's tensors are packed contiguously (one copy per block). The host buffer is ordinary memory registered with
`cudaHostRegister`: torch's pinned allocator rounds each allocation up to a power of two (8.4 GB of blocks would pin
~13-15 GB). The two device buffers are allocated once and reused across blocks and calls, so the allocator's reserved
memory stays at the first call's.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import ctypes
import functools
import itertools
import logging
import sys
import threading
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import torch

from fastforks._core.kernels import hip_dll, loaded_dll

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator

log = logging.getLogger("fastforks")
ALIGN = 256  # bytes: start of every tensor in the packed buffers
# Bound live per-image states across passes through the transformer. Count
# Marigold pixels after resizing and SeedVR2 pixels after padding, before upscaling.
GROUP_PIXELS = 8 * 256 * 384


_State = TypeVar("_State")
_Block = TypeVar("_Block")


def image_groups(
    images: torch.Tensor, *, pixels: int, budget: int = GROUP_PIXELS, limit: int = 8
) -> tuple[torch.Tensor, ...]:
    """Balance same-size images across the fewest traversals permitted by both limits.

    The caller supplies pixels per image after resizing. A single oversized image
    runs alone. For nine small images, groups of five and four use the same two
    weight passes as eight and one, with fewer live activations at the peak.
    """
    capacity = max(1, min(limit, budget // pixels))
    passes = max(1, (images.shape[0] + capacity - 1) // capacity)
    return torch.tensor_split(images, passes)


def interleave(  # noqa: PLR0913 - inputs, weights and four stages
    images: Iterable[torch.Tensor],
    blocks: Iterable[_Block],
    *,
    enter: Callable[[torch.Tensor], _State],
    step: Callable[[int, _Block, list[_State]], None],
    leave: Callable[[_State], torch.Tensor],
    decode: Callable[[torch.Tensor], torch.Tensor],
) -> list[torch.Tensor]:
    """Run a bounded group of independent images during one traversal of streamed weights.

    Each block's views are valid only until the iterator advances. Consume them for all images before
    requesting the next block. Keep attention and the two autoencoder passes single-image, and release
    every transformer state before decoding the first latent. The runner bounds group size by image area.
    """
    states = [enter(x) for x in images]
    try:
        for i, block in enumerate(blocks):
            step(i, block, states)
    finally:  # `HostBlocks.run` holds its lock until it ends: an error the caller keeps would keep it too
        getattr(blocks, "close", lambda: None)()
    latents = [leave(state) for state in states]
    del states
    return [decode(x) for x in latents]


def _up(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def available_host_bytes() -> int | None:
    """Host RAM available without swapping (Linux `MemAvailable`, Windows `ullAvailPhys`); None where unreadable."""
    if sys.platform == "win32":
        return _windows_available()
    try:
        with open("/proc/meminfo", encoding="ascii") as f:  # noqa: PTH123
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _windows_available() -> int | None:
    class _Status(ctypes.Structure):
        _fields_: ClassVar = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            *((name, ctypes.c_ulonglong) for name in ("total", "avail", "total_pf", "avail_pf", "total_v", "avail_v")),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _Status()
    status.dwLength = ctypes.sizeof(_Status)
    kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009 - ctypes.windll exists only on Windows
    ok = kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.avail) if ok else None


def require_host_ram(need: int, what: str) -> None:
    """Fail with a clear error when the free host RAM is clearly too small for `need` bytes of page-locked memory.

    Page-locked memory cannot be swapped: without the check the process is killed for lack of memory. Clearly too small:
    less than `need` plus 1 GiB for the rest of the process is available.
    """
    free = available_host_bytes()
    if free is not None and free < need + 2**30:
        msg = (
            f"{what} keeps its transformer blocks in {need / 2**30:.1f} GiB of page-locked host memory, but only "
            f"{free / 2**30:.1f} GiB of host RAM are available: free memory (close other programs), pass "
            "stream=False (the blocks then need the device memory instead) or use a machine with more RAM"
        )
        raise MemoryError(msg)


def _unregister(ptr: int) -> None:
    torch.cuda.cudart().cudaHostUnregister(ptr)


def _register_prefix(ptr: int, ends: list[int]) -> int:
    """Register `[ptr, ptr + ends[k])` for the largest `k` the OS allows (one registration); its size, 0 if none.

    `ends`: the block ends, increasing. The whole buffer is tried first; the OS limits page-locked memory (Windows: to
    about half of the RAM), so on failure the longest block prefix that registers is found by bisection.
    """
    cudart = torch.cuda.cudart()

    def register(n: int) -> bool:
        if int(cudart.cudaHostRegister(ptr, n, 0)) == 0:
            return True
        _clear_last_error()  # else the next CUDA call checked by torch (an allocation) raises this out-of-memory
        return False

    if register(ends[-1]):
        return ends[-1]
    lo, hi = 0, len(ends)  # block counts: a prefix of `hi` blocks fails, one of `lo` fits (0: nothing)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if register(ends[mid - 1]):
            cudart.cudaHostUnregister(ptr)
            lo = mid
        else:
            hi = mid
    if lo == 0 or not register(ends[lo - 1]):
        return 0
    return ends[lo - 1]


@functools.cache
def _runtime() -> ctypes.CDLL | None:
    """The CUDA or HIP runtime library torch loaded (the same instance and error state); None if not found."""
    if sys.platform == "win32":
        return _windows_runtime()
    try:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8")
        name = "/libamdhip64.so" if torch.version.hip else "/libcudart.so"
        # The path is the sixth field and may hold spaces.
        found = {line.split(None, 5)[5] for line in maps.splitlines() if name in line}
        if len(found) == 1:
            return ctypes.CDLL(found.pop())
    except OSError:
        pass
    return None


def _windows_runtime() -> ctypes.CDLL | None:
    """Find an already loaded CUDA or HIP runtime, including in a conda environment outside `torch/lib`."""
    if torch.version.hip:
        return loaded_dll(hip_dll())
    if torch.version.cuda is None:
        return None
    major = torch.version.cuda.split(".", 1)[0]
    name = f"cudart64_{'110' if major == '11' else major}.dll"
    get_handle = getattr(ctypes, "windll").kernel32.GetModuleHandleW  # noqa: B009 - Windows only
    get_handle.argtypes, get_handle.restype = [ctypes.c_wchar_p], ctypes.c_void_p
    wheel_path = str(Path(torch.__file__).parent / "lib" / name)
    handle = get_handle(wheel_path) or get_handle(name)
    # Torch holds the DLL loaded. Wrapping its handle avoids a DLL search or loading another copy.
    return ctypes.CDLL(name, handle=handle) if handle else None


def _clear_last_error() -> None:
    """Reset the runtime's last error (`cudaGetLastError`), which a failed `cudaHostRegister` leaves set."""
    lib = _runtime()
    if lib is None:
        msg = "cudaHostRegister failed, and the runtime library to reset its error was not found"
        raise RuntimeError(msg)
    if torch.version.hip:
        lib.hipGetLastError()
    else:
        lib.cudaGetLastError()


def choose_kept(sizes: list[int], starts: list[int], pinned: int, budget: int) -> list[int]:
    """The blocks to keep on the device within `budget` bytes, in order.

    The blocks not page-locked (past `pinned`) come first: their uploads do not overlap the computation. The rest are
    spread evenly over the sequence, so each streamed block uploads while the blocks around it compute.
    """
    pageable = [a + n > pinned for a, n in zip(starts, sizes, strict=True)]
    return _choose(sizes, pageable, budget)


def _choose(sizes: list[int], pageable: list[bool], budget: int) -> list[int]:
    chosen: set[int] = set()
    left = budget
    for i in range(len(sizes)):
        if pageable[i] and sizes[i] <= left:
            chosen.add(i)
            left -= sizes[i]
    rest = [i for i in range(len(sizes)) if i not in chosen]
    fit = itertools.accumulate(sorted(sizes[i] for i in rest))
    k = sum(1 for _ in itertools.takewhile(lambda c: c <= left, fit))
    for a, i in enumerate(rest):  # where `(a + 1) k / n` passes an integer: k blocks evenly spread
        if (a + 1) * k // len(rest) > a * k // len(rest) and sizes[i] <= left:
            chosen.add(i)
            left -= sizes[i]
    # Differently sized blocks can leave a hole after spreading the hits. Fill it with the largest that fit.
    for i in sorted(set(range(len(sizes))) - chosen, key=lambda i: (-sizes[i], i)):
        if sizes[i] <= left:
            chosen.add(i)
            left -= sizes[i]
    return sorted(chosen)


_BUILD: contextvars.ContextVar[list[HostBlocks] | None] = contextvars.ContextVar("streamed_weights", default=None)


@contextlib.contextmanager
def collect_blocks() -> Generator[list[HostBlocks]]:
    """Collect only the block sequences constructed by this load, including those hidden in callables."""
    groups: list[HostBlocks] = []
    token = _BUILD.set(groups)
    try:
        yield groups
    finally:
        _BUILD.reset(token)


def _plan(groups: list[HostBlocks], budget: int) -> list[list[int]]:
    """Distribute one byte budget across sequences, preferring pageable transfers, then evenly spaced hits."""
    sizes = [size for group in groups for size in group.sizes]
    pageable = [
        start + size > group.pinned for group in groups for start, size in zip(group.starts, group.sizes, strict=True)
    ]
    chosen = set(_choose(sizes, pageable, budget))
    offset = 0
    plans = []
    for group in groups:
        plans.append([i for i in range(len(group)) if offset + i in chosen])
        offset += len(group)
    return plans


def cache_weights(groups: list[HostBlocks], budget: int) -> int:
    """Replace the resident set under the caller's model lock. Upload newly selected blocks on the next call."""
    plans = _plan(groups, budget)
    with contextlib.ExitStack() as locks:
        for group in groups:
            locks.enter_context(group._lock)  # noqa: SLF001 - commit all groups atomically
        for group, plan in zip(groups, plans, strict=True):
            if group.captured and list(group.kept) != plan:
                msg = "Configure streamed weights before capturing the model in a CUDA graph"
                raise RuntimeError(msg)
        used = 0
        for group, plan in zip(groups, plans, strict=True):
            group._set_kept(plan)  # noqa: SLF001 - under the same lock as keep()
            used += sum(group.sizes[i] for i in plan)
        return used


READERS = (
    4  # fixed: `HostBlocks(workers=)` for checkpoint reads; marigold-v2-depth (9 GB) load 3.15 -> 2.0 s (8: 2.0 s)
)
"""Parallel reads that fill the host blocks from one safetensors file (Windows NVMe, warm file cache)."""


class HostBlocks:
    """The blocks' tensors, packed per block in one registered host buffer; `run` streams them to the device."""

    def __init__(
        self,
        blocks: list[dict[str, tuple[torch.dtype, torch.Size]]],
        fill: Callable[[str, torch.Tensor], None],
        *,
        workers: int = 1,
    ) -> None:
        """`blocks`: per block the checkpoint key -> (dtype, shape); `fill(key, dst)` copies that tensor into `dst`.

        `workers` > 1 fills that many blocks at once; `fill` must then be thread-safe (`SafetensorsReader.read_into`).
        """
        self._lock = threading.Lock()
        self.layout: list[list[tuple[str, torch.dtype, torch.Size, int, int]]] = []
        self.starts: list[int] = []
        pos = 0
        for spec in blocks:
            self.starts.append(pos)
            rows, off = [], 0
            for k, (dt, shape) in spec.items():
                n = shape.numel() * dt.itemsize
                rows.append((k, dt, shape, off, n))
                off = _up(off + n)
            self.layout.append(rows)
            pos += off
        self.sizes = [s - a for a, s in zip(self.starts, [*self.starts[1:], pos], strict=True)]
        require_host_ram(pos, "this model")
        self.buf = torch.empty(pos, dtype=torch.uint8)

        def fill_block(i: int) -> None:
            for k, dt, shape, off, n in self.layout[i]:
                a = self.starts[i] + off
                fill(k, self.buf[a : a + n].view(dt).view(shape))

        if workers > 1:
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                list(pool.map(fill_block, range(len(self.layout))))  # re-raises the first error
        else:
            for i in range(len(self.layout)):
                fill_block(i)
        ptr = self.buf.data_ptr()
        self.pinned = _register_prefix(ptr, [*self.starts[1:], pos])
        if self.pinned == 0:
            msg = f"cudaHostRegister of the {pos / 2**30:.1f} GiB block buffer failed"
            raise RuntimeError(msg)
        if self.pinned < pos:  # Windows page-locks at most about half of the RAM (15.1 GiB of 32 GB)
            log.warning(
                "the OS page-locked %.1f of the %.1f GiB of streamed blocks; the other blocks upload from pageable"
                " memory, without overlapping the computation (slower). More RAM, or a smaller variant / NF4 where"
                " the model offers one, keeps every block page-locked",
                self.pinned / 2**30,
                pos / 2**30,
            )
        weakref.finalize(self, _unregister, ptr)  # before the buffer is freed (the finalizer runs first)
        self.dev: list[torch.Tensor] = []
        self._dev_stream: torch.cuda.Stream | None = None
        self.side: torch.cuda.Stream | None = None
        # Each entry aliases one current staging buffer or resident copy. Rebuild on
        # changes to the budget, device or buffer geometry. No extra device storage.
        self._view_cache: dict[int, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}
        self.kept: dict[int, torch.Tensor | None] = {}  # `keep`: block -> its device copy (None until the first run)
        self.uploaded = [torch.cuda.Event(), torch.cuda.Event()]
        self.free = [torch.cuda.Event(), torch.cuda.Event()]
        self.captured = False
        if (groups := _BUILD.get()) is not None:
            groups.append(self)

    def __len__(self) -> int:
        """Number of blocks."""
        return len(self.layout)

    def keep(self, budget: int) -> int:
        """Keep blocks on the device (uploaded once, at the next `run`) within `budget` bytes; the bytes kept.

        See `choose_kept`. A new budget replaces the old one (0: stream every block again).
        """
        with self._lock:
            chosen = choose_kept(self.sizes, self.starts, self.pinned, budget)
            self._set_kept(chosen)
            return sum(self.sizes[i] for i in chosen)

    def _set_kept(self, chosen: list[int]) -> None:
        if list(self.kept) == chosen:
            return
        if self.captured:
            msg = "Configure streamed weights before capturing the model in a CUDA graph"
            raise RuntimeError(msg)
        self._view_cache = {}
        self.kept = {i: self.kept.get(i) for i in chosen}

    def _views(self, i: int, dev: torch.Tensor) -> dict[str, torch.Tensor]:
        cached = self._view_cache.get(i)
        if cached is None or cached[0] is not dev:
            state = {k: dev[off : off + n].view(dt).view(shape) for k, dt, shape, off, n in self.layout[i]}
            cached = self._view_cache[i] = dev, state
        return cached[1].copy()

    def _upload(self, i: int, j: int) -> None:
        assert self.side is not None  # noqa: S101 - set by run
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.free[j])  # the block that used this buffer has finished
            a, n = self.starts[i], self.sizes[i]
            self.dev[j][:n].copy_(self.buf[a : a + n], non_blocking=True)
            self.uploaded[j].record(self.side)

    def run(self, device: torch.device) -> Iterable[dict[str, torch.Tensor]]:
        """Yield read-only tensor views valid for this iteration, uploading the next block during computation."""
        # Two callers share the upload buffers and block shells.
        # Serialize enqueueing; CUDA events still overlap transfers with computation.
        with self._lock:
            yield from self._run(device)

    def _prepare(self, device: torch.device, main: torch.cuda.Stream, streamed: list[int]) -> None:
        """Upload the kept blocks not yet on `device`; the two upload buffers for the streamed ones."""
        for i, kept in self.kept.items():
            if kept is None or kept.device != device:
                self._view_cache.pop(i, None)
                a, n = self.starts[i], self.sizes[i]
                self.kept[i] = self.buf[a : a + n].to(device)
        if not streamed:
            self.dev = []
            self._dev_stream = None
            return
        # A partial cache can leave one upload, or different peak sizes on alternating buffers.
        sizes = [max(self.sizes[i] for i in streamed[j::2]) for j in range(min(2, len(streamed)))]
        if self._dev_stream is None or self._dev_stream.device != device or [t.numel() for t in self.dev] != sizes:
            self._view_cache.clear()
            self.dev = []
            self.dev = [torch.empty(size, dtype=torch.uint8, device=device) for size in sizes]
            self._dev_stream = main
            self.side = torch.cuda.Stream(device)
            self.side.wait_stream(main)
            for buf in self.dev:
                buf.record_stream(self.side)
        if main != self._dev_stream:
            for buf in self.dev:
                buf.record_stream(main)

    def _run(self, device: torch.device) -> Iterable[dict[str, torch.Tensor]]:
        main = torch.cuda.current_stream(device)
        if not self.captured and torch.cuda.is_current_stream_capturing():
            self.captured = True
        streamed = [i for i in range(len(self)) if i not in self.kept]
        self._prepare(main.device, main, streamed)
        if streamed:
            self._upload(streamed[0], 0)
        s = 0  # streamed blocks so far; streamed block s uses device buffer s % 2
        for i in range(len(self)):
            kept = self.kept.get(i)
            if kept is not None:
                # A subsequent budget change may release the last reference on a different caller stream.
                kept.record_stream(main)
                yield self._views(i, kept)
                continue
            j = s % 2
            main.wait_event(self.uploaded[j])
            if s + 1 < len(streamed):
                self._upload(streamed[s + 1], (s + 1) % 2)
            s += 1
            try:
                yield self._views(i, self.dev[j])
            finally:
                self.free[j].record(main)


# Resolve names only once. The shells are private, fixed inference blocks, and the host
# sequence holds its lock across each call. Every entry is restored to meta on exit.
_Slot = tuple[dict[str, Any], str, torch.Tensor, str, torch.Size]


def _slots(block: torch.nn.Module, aliases: dict[str, tuple[str, torch.Size]]) -> list[_Slot]:
    slots: list[_Slot] = []
    for name, (key, shape) in aliases.items():
        path, _, leaf = name.rpartition(".")
        owner = block.get_submodule(path)
        fields: dict[str, Any] = owner._parameters if leaf in owner._parameters else owner._buffers  # noqa: SLF001
        slots.append((fields, leaf, fields[leaf], key, shape))
    return slots


def _call_block(
    block: torch.nn.Module,
    slots: list[_Slot],
    state: dict[str, torch.Tensor],
    /,
    *args: Any,  # noqa: ANN401 - each block has its own signature
    **kwargs: Any,  # noqa: ANN401 - each block has its own signature
) -> torch.Tensor:
    try:
        for fields, leaf, _, key, shape in slots:
            value = state[key]
            fields[leaf] = value if value.shape == shape else value.view(shape)
        return block(*args, **kwargs)
    finally:
        for fields, leaf, original, _, _ in slots:
            fields[leaf] = original


class StreamedModuleList(torch.nn.Module):
    """An inference-only block sequence. Each yielded callable is valid for its iteration."""

    target: torch.Tensor

    def __init__(self, blocks: Iterable[torch.nn.Module], device: torch.device) -> None:
        """Pack CPU weights and buffers once, preserving aliases introduced by fp16 kernel rewrites."""
        super().__init__()
        self.shells = list(blocks)  # kept on meta outside the registered tree when the parent moves
        self.register_buffer("target", torch.empty(0, device=device), persistent=False)
        tensors: dict[str, torch.Tensor] = {}
        layout = []
        self._slots: list[list[_Slot]] = []
        for i, block in enumerate(self.shells):
            unique = {}
            spec = {}
            aliases = {}
            for name, tensor in itertools.chain(
                block.named_parameters(remove_duplicate=False), block.named_buffers(remove_duplicate=False)
            ):
                value = tensor.detach()
                # A linear matrix and its contiguous 1x1-convolution view share the same bytes.
                # For other strides preserve each view's logical element order during packing.
                identity = (
                    value.data_ptr(),
                    value.numel(),
                    value.dtype,
                    () if value.is_contiguous() else (value.shape, value.stride()),
                )
                key = unique.get(identity)
                if key is None:
                    key = unique[identity] = f"{i}.{name}"
                    tensors[key] = value
                    spec[key] = (value.dtype, value.shape)
                aliases[name] = (key, value.shape)
            layout.append(spec)
            block.to("meta")
            self._slots.append(_slots(block, aliases))

        def fill(key: str, dst: torch.Tensor) -> None:
            dst.copy_(tensors.pop(key))

        self.host = HostBlocks(layout, fill)

    def __len__(self) -> int:
        """Number of transformer blocks."""
        return len(self.shells)

    def __iter__(self) -> Iterator[Callable[..., torch.Tensor]]:
        """Stage one block ahead while the caller computes the current block."""
        for block, slots, buffers in zip(self.shells, self._slots, self.host.run(self.target.device), strict=True):
            yield functools.partial(_call_block, block, slots, buffers)
