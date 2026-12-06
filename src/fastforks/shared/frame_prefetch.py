"""Frame loading ahead of the video loop (no PyTorch, no MLX: `video` and the MLX runner share it)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = ["prefetch"]

_T = TypeVar("_T")


def prefetch(load: Callable[[int], _T], n: int) -> Iterator[_T]:
    """`load(0) ... load(n - 1)`, each loaded in a worker thread while the caller works on the previous one.

    Frame decoding (PIL releases the GIL) overlaps the GPU work of the previous frame, as upstream
    `async_loading_frames`.
    """
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(load, 0)
        for t in range(n):
            x = nxt.result()
            if t + 1 < n:
                nxt = pool.submit(load, t + 1)
            yield x
