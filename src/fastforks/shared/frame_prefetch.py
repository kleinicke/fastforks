"""Load the next video frame while the caller works on the previous frame."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import torch

__all__ = ["prefetch", "prefetch_tensors"]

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
