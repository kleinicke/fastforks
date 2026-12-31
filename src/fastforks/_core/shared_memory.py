"""Room for the GPU of a board that shares its memory with the system (NVIDIA Jetson)."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import mmap
import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

torch = lazy("torch")

_KEEP = 768 << 20  # bytes left to the system and other programs
_WORTH = 256 << 20  # less than this is not worth a second attempt
_MADV_PAGEOUT = 21  # Linux 5.4
_LOOK_S, _PAUSE_S = 0.02, 0.3  # between two looks at the free memory, and after a drop


def _meminfo() -> tuple[int, int]:
    """The system's free bytes, and those it could free (`MemFree`, `MemAvailable`)."""
    rows = (line.split() for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines())
    kb = {row[0]: int(row[1]) for row in rows}
    return kb["MemFree:"] << 10, kb["MemAvailable:"] << 10


def hidden_room(device: torch.device) -> int:
    """Bytes that `make_room` can free for the GPU: 0 unless it shares the system's memory and files fill much of it."""
    if sys.platform != "linux" or device.type != "cuda" or not torch.cuda.get_device_properties(device).is_integrated:
        return 0
    free, available = _meminfo()
    return available - _KEEP if available - _KEEP - free >= _WORTH else 0


def make_room(device: torch.device) -> bool:
    """Turn the system's file cache into free memory; whether a GPU allocation that failed is worth a second attempt.

    A Jetson's driver refuses memory (`NvMapMemAllocInternalTagged: ... error 12`) while the cache of files read before,
    the weights for one, holds gigabytes that the system would give to any other program: on an Orin Nano with 8 GB,
    `llmdet-large` ran out of memory in every other process with 3 GB in that cache. Without root the way to them is to
    ask for ordinary memory and to give it back: 0.5 s per GB.
    """
    if not (size := hidden_room(device)):
        return False
    gc.collect()  # tensors of the failed attempt in reference cycles
    torch.cuda.empty_cache()
    populate = getattr(mmap, "MAP_POPULATE", 0)  # Linux only
    with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | populate):
        return True


def drop_files(files: Sequence[Path]) -> None:
    """Take the files out of memory, mapped ones too, if less than `_KEEP` is free; a later read takes the disk.

    After a load, so that the caller's own tensors find room: `x.to("cuda")` failed with 130 MB free, 3 GB in the cache.
    """
    if not files or _meminfo()[0] >= _KEEP:
        return
    paths, libc = {str(p.resolve()) for p in files}, ctypes.CDLL(None)
    for line in Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace").splitlines():
        span, *_, name = line.split(maxsplit=5)
        if name in paths:
            start, end = (int(x, 16) for x in span.split("-"))
            libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), _MADV_PAGEOUT)
    for path in paths:  # read ahead, but not mapped yet
        with contextlib.suppress(OSError), Path(path).open("rb", buffering=0) as f:
            if sys.platform == "linux":  # always: `hidden_room` is 0 elsewhere
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@contextlib.contextmanager
def files_make_way(paths: Sequence[Path]) -> Generator[None]:
    """While a model loads from the files `paths`, drop them from memory whenever less than `_KEEP` is free (Linux).

    A load leaves what it read in the file cache, which grows as fast as the model on the GPU: `anysplat` (2.9 GB) ran
    out of memory on an 8 GB Orin Nano with 3 GB in it. Only for a second attempt: the disk may have to read twice.
    """
    done = threading.Event()

    def watch() -> None:
        while not done.wait(_LOOK_S):
            if _meminfo()[0] < _KEEP:
                drop_files(paths)
                done.wait(_PAUSE_S)

    thread = threading.Thread(target=watch, name="fastforks-make-way", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
