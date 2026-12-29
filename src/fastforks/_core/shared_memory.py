"""Room for the GPU of a board that shares its memory with the system (NVIDIA Jetson)."""

from __future__ import annotations

import gc
import mmap
import sys
from pathlib import Path

from fastforks._core.lazy import lazy

torch = lazy("torch")

_KEEP = 768 << 20  # bytes left to the system and other programs
_WORTH = 256 << 20  # less than this is not worth a second attempt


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
