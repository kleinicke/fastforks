"""Small host <-> device copies of the video loops that never block the host (pinned memory)."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

__all__ = ["HostCopies", "collect", "host_frames", "store_frames", "to_device"]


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


def _host_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.bool if x.dtype is torch.bool else torch.float32


def collect(frames: Iterator[dict[str, torch.Tensor]], n: int, *, owned: bool = False) -> dict[str, torch.Tensor]:
    """The `n` frames' tensors as `[n, ...]` host tensors (bool or float32), without a host sync per frame.

    `owned`: the frames' tensors are not written to later (`HostCopies.put_owned`).
    """
    first = next(frames)
    if n == 1 and not next(iter(first.values())).is_cuda:
        return {k: x[None].to(_host_dtype(x)) for k, x in first.items()}
    host = HostCopies({k: torch.empty(n, *x.shape, dtype=_host_dtype(x)) for k, x in first.items()})
    put = host.put_owned if owned and n > 1 else host.put
    put(0, **first)
    del first
    t = 1  # no `enumerate`: it would keep the last frame's tensors during the next step
    for xs in frames:
        put(t, **xs)
        del xs
        t += 1
    host.flush()
    return host.out


class _Rows(HostCopies):
    """Hands out each frame's host tensors in order."""

    def __init__(self) -> None:
        super().__init__({})
        self.rows: deque[dict[str, torch.Tensor]] = deque()

    def _write_frame(self, t: int, bufs: dict[str, torch.Tensor]) -> None:  # noqa: ARG002 - in order
        self.rows.append({k: b.to(_host_dtype(b), copy=True) for k, b in bufs.items()})


def host_frames(frames: Iterator[dict[str, torch.Tensor]]) -> Iterator[dict[str, torch.Tensor]]:
    """Each frame's tensors on the host (bool or float32), in order; a CUDA frame follows two frames later."""
    copies = _Rows()
    for xs in frames:
        if next(iter(xs.values())).is_cuda:
            copies.put(0, **xs)
        else:
            copies.rows.append({k: x.to(_host_dtype(x)) for k, x in xs.items()})
        del xs
        while copies.rows:
            yield copies.rows.popleft()
    copies.flush()
    yield from copies.rows


def store_frames(frames: Iterable[torch.Tensor], count: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Collect independently owned video features on the host with bounded transfer buffers."""
    if device.type != "cuda" or count < 2:  # noqa: PLR2004 - overlap requires another frame
        return tuple(frame.cpu() for frame in frames)
    copies = _FrameCopies()
    for frame in frames:
        copies.append(frame)
    copies.flush()
    return tuple(copies.frames)
