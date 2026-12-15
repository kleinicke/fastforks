"""Small host <-> device copies of the video loops that never block the host (pinned memory)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["HostCopies", "store_frames", "to_device"]


def to_device(values: list[int], device: torch.device) -> torch.Tensor:
    """A small int64 tensor of `values` on `device`.

    On a GPU via pinned memory: no host sync (a pageable copy, `torch.tensor(..., device=cuda)`, waits for the stream).
    """
    x = torch.tensor(values)
    return x.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else x.to(device)


class HostCopies:
    """Device tensors -> host tensors `out[name][t]` without blocking the host.

    Through a ring of pinned buffers, each drained (its copy waited for) when it is reused; `flush` drains all. CPU
    tensors are copied at once.
    """

    def __init__(self, out: dict[str, torch.Tensor], depth: int = 2) -> None:
        """Targets `out` (name -> `[T, ...]` host tensor); `depth` frames in flight."""
        self.out = out
        self.ring: list[tuple[int, dict[str, torch.Tensor], torch.cuda.Event] | None] = [None] * depth
        self.bufs: list[dict[str, torch.Tensor]] = [{} for _ in range(depth)]
        self.copy_stream: torch.cuda.Stream | None = None
        self.n = 0

    def put(self, t: int, **xs: torch.Tensor) -> None:
        """`out[name][t] = x` for each `name=x`, once the copy is done (at the latest at `flush`)."""
        if not next(iter(xs.values())).is_cuda:
            for k, x in xs.items():
                self.out[k][t] = x
            return
        i, self.n = self.n % len(self.ring), self.n + 1
        self._drain(i)
        bufs = self.bufs[i]
        for k, x in xs.items():
            if k not in bufs or bufs[k].shape != x.shape or bufs[k].dtype != x.dtype:
                bufs[k] = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
            bufs[k].copy_(x, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self.ring[i] = (t, bufs, done)

    def put_owned(self, t: int, **xs: torch.Tensor) -> None:
        """Copy frame outputs on a side stream. The caller must leave their storage unmodified."""
        first = next(iter(xs.values()))
        if not first.is_cuda:
            self.put(t, **xs)
            return
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=first.device)
        stream = self.copy_stream
        stream.wait_stream(torch.cuda.current_stream(first.device))
        with torch.cuda.stream(stream):
            self.put(t, **xs)
        for x in xs.values():
            x.record_stream(stream)

    def _drain(self, i: int) -> None:
        if (slot := self.ring[i]) is not None:
            t, bufs, done = slot
            done.synchronize()
            self._write_frame(t, bufs)
            self.ring[i] = None

    def _write_frame(self, t: int, bufs: dict[str, torch.Tensor]) -> None:
        for k, b in bufs.items():
            self.out[k][t] = b

    def flush(self) -> None:
        """Wait for the copies in flight and write them."""
        for j in range(len(self.ring)):
            self._drain((self.n + j) % len(self.ring))


class _FrameCopies(HostCopies):
    """Retain independently owned, pageable feature tensors while reusing two pinned transfer buffers."""

    def __init__(self) -> None:
        super().__init__({})
        self.frames: list[torch.Tensor] = []

    def append(self, features: torch.Tensor) -> None:
        index = len(self.frames)
        self.frames.append(torch.empty_like(features, device="cpu"))
        self.put_owned(index, features=features)

    def _write_frame(self, t: int, bufs: dict[str, torch.Tensor]) -> None:
        self.frames[t].copy_(bufs["features"])


def store_frames(frames: Iterable[torch.Tensor], count: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Collect independently owned video features on the host with bounded transfer buffers."""
    if device.type != "cuda" or count < 2:  # noqa: PLR2004 - overlap requires another frame
        return tuple(frame.cpu() for frame in frames)
    copies = _FrameCopies()
    for frame in frames:
        copies.append(frame)
    copies.flush()
    return tuple(copies.frames)
