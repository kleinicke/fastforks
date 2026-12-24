"""Task-generic benchmarking (`fastforks bench`): synthetic inputs, the per-task input hook and wall-time medians.

Every task's `_api` module defines `bench_inputs(model, size) -> (args, kwargs)`: the positional and keyword arguments
of one representative call of `model` on synthetic data of `size` (a pair for stereo, an image for depth, a centre
point prompt for promptable segmentation, `size.views` views for multi-view). The CLI times `model(*args, **kwargs)`.
"""

from __future__ import annotations

import importlib
import statistics
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from fastforks._core import arrays
from fastforks._core.errors import FastforksError
from fastforks._core.lazy import lazy

WARMUP = 15  # calls before timing: a new size's CUDA graph is captured and kept or dropped by then
SLOW_S = 5.0  # a model that has warmed up for this long is launched far faster than it runs: 4 calls are enough

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    import torch.nn.functional as F

    from fastforks._core.model import Model
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")


BenchInputs: TypeAlias = tuple[tuple[Any, ...], dict[str, Any]]
"""`(args, kwargs)` of one model call."""


@dataclass(frozen=True)
class BenchSize:
    """What `fastforks bench` asks for; each task's `bench_inputs` uses the fields that apply to it.

    Attributes:
        height: Image height in pixels.
        width: Image width in pixels.
        views: Views per scene (multi-view tasks).
    """

    height: int
    width: int
    views: int = 8


def bench_inputs(model: Model, size: BenchSize) -> BenchInputs:
    """The task's `bench_inputs(model, size)` (from `fastforks.<task>._api`).

    Raises:
        FastforksError: The task defines no `bench_inputs`.
    """
    task = model.card.task
    hook: Callable[[Model, BenchSize], BenchInputs] | None = getattr(
        importlib.import_module(f"fastforks.{task}._api"), "bench_inputs", None
    )
    if hook is None:
        msg = f"bench is not implemented for {task} models (fastforks.{task}._api defines no bench_inputs)"
        raise FastforksError(msg)
    return hook(model, size)


def input_device(model: Model) -> torch.device:
    """Where `bench_inputs` makes its tensors: where `model` takes its inputs, the CPU for an array runner."""
    device = model._device  # noqa: SLF001 - the library's own benchmark
    return torch.device("cpu") if device is arrays.HOST else device


def synthetic_pair(height: int, width: int, device: torch.device, *, shift: int = 8) -> tuple[torch.Tensor, ...]:
    """A textured RGB pair `[1, 3, H, W]` in `[0, 1]` whose right view is the left shifted by `shift` px (checks).

    On `arrays.HOST` (an array runner's input device) the pair stays on the CPU: the runner converts it to NumPy.
    """
    if device is arrays.HOST:
        device = torch.device("cpu")
    gen = torch.Generator().manual_seed(0)
    coarse = torch.rand(1, 3, height // 16 + 2, (width + shift) // 16 + 2, generator=gen)
    img = F.interpolate(coarse, size=(height, width + shift), mode="bicubic", align_corners=False)
    img = (0.7 * img + 0.3 * torch.rand(img.shape, generator=gen)).clamp(0, 1).to(device)
    return img[..., :width].contiguous(), img[..., shift:].contiguous()


def synthetic_image(height: int, width: int, device: torch.device) -> torch.Tensor:
    """A textured RGB image `[1, 3, H, W]` in `[0, 1]` (the left view of `synthetic_pair`)."""
    return synthetic_pair(height, width, device)[0]


def warm_up(fn: Any, sync: Any = lambda: None, calls: int = WARMUP) -> None:  # noqa: ANN401 - any callables
    """Call `fn()` (and `sync()`) until it is at its final speed: `calls` times, or 4 to `SLOW_S` seconds."""
    begin = time.perf_counter()
    for i in range(calls):
        if i >= 4 and time.perf_counter() - begin > SLOW_S:  # noqa: PLR2004 - see SLOW_S
            break
        fn()
        sync()


def median_ms(fn: Any, *, device: str | None, runs: int = 10, warmup: int = WARMUP) -> float:  # noqa: ANN401 - any callable
    """Median wall time of `fn()` in ms after `warmup` calls (on a GPU `device`, synchronised before and after each)."""
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device or "", lambda: None)
    times = []
    warm_up(fn, sync, warmup)
    for _ in range(runs):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)
