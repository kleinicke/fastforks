"""Video loops frame by frame: the next frame loaded ahead, videos of unknown length, a context per step."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from contextlib import AbstractContextManager

    import torch

__all__ = ["Arriving", "prefetch", "prefetch_tensors", "stepped"]

_T = TypeVar("_T")


class _EndOfVideoError(Exception):
    """An `Arriving` video has no more frames."""


class Arriving(Generic[_T]):
    """The frames of an iterator as the sequence the video loops read: each once and in order, no known length."""

    def __init__(self, frames: Iterator[_T]) -> None:
        """`frames`: the iterator."""
        self.frames = frames

    def __len__(self) -> int:
        """More frames than any video has: `prefetch` ends with the iterator."""
        return sys.maxsize

    def __getitem__(self, t: int) -> _T:
        """The next frame, which is frame `t`."""
        for x in self.frames:
            return x
        raise _EndOfVideoError


def stepped(items: Iterator[_T], context: Callable[[], AbstractContextManager[object]]) -> Iterator[_T]:
    """`items`, each computed inside a fresh `context()`: nothing stays entered while the caller has the item."""
    while True:
        with context():
            x = next(items, None)
        if x is None:
            return
        yield x
        del x


def prefetch(load: Callable[[int], _T], n: int) -> Iterator[_T]:
    """`load(0) ... load(n - 1)`, each loaded in a worker thread while the caller works on the previous one.

    Ends early with the frames of an `Arriving` video.

    Frame decoding (PIL releases the GIL) overlaps the GPU work of the previous frame, as upstream
    `async_loading_frames`.
    """
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(load, 0)
        for t in range(n):
            try:
                x = nxt.result()
            except _EndOfVideoError:
                return
            if t + 1 < n:
                nxt = pool.submit(load, t + 1)
            yield x


def prefetch_tensors(load: Callable[[int], torch.Tensor], n: int, device: torch.device) -> Iterator[torch.Tensor]:
    """Prefetch on a CUDA stream and make each frame ready on the caller's stream."""
    if device.type != "cuda":
        yield from prefetch(load, n)
        return
    import torch  # noqa: PLC0415 - MLX video uses the framework-independent loader

    consumer = torch.cuda.current_stream(device)
    producer = torch.cuda.Stream(device=device)
    producer.wait_stream(consumer)  # input frames can already have pending writes on the caller's stream

    def fetch(t: int) -> tuple[torch.Tensor, torch.cuda.Event]:
        with torch.cuda.stream(producer), torch.inference_mode():
            x = load(t)
            return x, producer.record_event()

    for x, ready in prefetch(fetch, n):
        consumer.wait_event(ready)
        if x.is_cuda:
            x.record_stream(consumer)
        yield x
