"""Measure exact, instance-local Linux CUDA graph workloads with public model calls."""

from __future__ import annotations

import logging
import statistics
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from fastforks._core import linux_graph_defaults as defaults
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.image import Image, _is_pil
from fastforks.shared.cuda_graphs import count_replays, graph_request

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core._measured_graphs import MeasuredKey
    from fastforks._core.bench import BenchInputs
    from fastforks._core.model import Model

_REQUESTS = 15
_MIN_SAVING = 0.05
_LIMIT = 32
_LOG = logging.getLogger("fastforks")


def _workload(task: str, inputs: BenchInputs) -> object:
    args, kwargs = inputs
    if len(args) == 2 and task in {"stereo", "flow", "interpolation"} and not kwargs:  # noqa: PLR2004
        return defaults.ImagePair(*args)
    if len(args) != 1:
        return None
    if task == "restoration" and kwargs.keys() == {"tile"} and type(kwargs["tile"]) is int:  # exact type: not a module
        return defaults.TiledImage(args[0], kwargs["tile"])
    if task == "pose" and kwargs.keys() == {"boxes"}:
        return defaults.PoseBoxes(args[0], kwargs["boxes"])
    if len(kwargs) == 1:
        keyword, guide = next(iter(kwargs.items()))
        if (task, keyword) in defaults.GUIDE_ROUTES:
            return defaults.ImageGuide(args[0], guide, keyword)
    return None if kwargs else args[0]


def _snapshot(result: Any) -> dict[str, torch.Tensor]:  # noqa: ANN401 - task-specific output fields
    """Own copies on the host. A later replay must not overwrite the reference tensors."""
    if isinstance(result, list):
        # Detection and pose return a list even for a BCHW request with one image.
        if len(result) != 1:
            return {}
        result = result[0]
    if not hasattr(result, "_tensors"):
        return {}
    saved = {}
    for key, value in result._tensors().items():  # noqa: SLF001 - shared output mixin
        for i, t in enumerate(value if isinstance(value, tuple) else (value,)):
            if t is None:
                continue
            if not isinstance(t, torch.Tensor) or not torch.isfinite(t).all():
                return {}
            saved[f"{key}:{i}"] = t.to("cpu", copy=True)
    return saved


def _matches(expected: dict[str, torch.Tensor], actual: dict[str, torch.Tensor]) -> bool:
    return (
        bool(expected)
        and expected.keys() == actual.keys()
        and all(a.dtype == actual[k].dtype and torch.equal(a, actual[k]) for k, a in expected.items())
    )


def _trial(run: Callable[[int], Any], device: torch.device) -> tuple[float, float]:
    torch.cuda.synchronize(device)
    times = []
    for i in range(_REQUESTS):
        start = time.perf_counter()
        run(i)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return sum(times), statistics.median(times[-8:])


def _flipped(inputs: BenchInputs, dim: int) -> BenchInputs:
    """Vary the data without changing the measured memory layout of consecutive frames."""
    args, kwargs = inputs
    if "tile" in kwargs:
        return (args[0].flip([dim]),), kwargs
    if len(args) == 1 and _is_pil(args[0]):
        op = Image.Transpose.FLIP_LEFT_RIGHT if dim == -1 else Image.Transpose.FLIP_TOP_BOTTOM
        return (args[0].transpose(op),), {}
    if len(args) == 1 and isinstance(args[0], np.ndarray):
        # HWC flips run along width and height. Preserve the cost of copying read-only inputs.
        image = np.flip(args[0], axis=dim - 1).copy()
        image.flags.writeable = args[0].flags.writeable
        return (image,), {}
    if len(args) == 2 and defaults._adjacent_rgb_pair(defaults.ImagePair(*args), args[0].device):  # noqa: PLR2004, SLF001
        frames = torch.cat((args[0], args[1][-1:])).flip([dim]).contiguous(memory_format=torch.channels_last)
        images = (frames[:-1], frames[1:])
    else:
        images = tuple(x.flip([dim]) for x in args)
    # Reverse person order without changing xyxy coordinates. Spatial guides follow the image.
    return images, {name: x.flip([0 if name == "boxes" else dim]) for name, x in kwargs.items()}


def _compare(model: Model, inputs: BenchInputs) -> bool:
    variants = [inputs, _flipped(inputs, -1), _flipped(inputs, -2)]
    device = model._device  # noqa: SLF001 - active inference device

    def run(i: int) -> Any:  # noqa: ANN401 - task-specific model result
        args, kwargs = variants[i % len(variants)]
        return model(*args, **kwargs)

    with graph_request(allow_replay=False):
        expected = [_snapshot(run(i)) for i in range(len(variants))]
    if not all(expected) or all(_matches(expected[0], sample) for sample in expected[1:]):
        return False
    eager, replay = [], []
    # Each trial starts without captured graphs. Finish with the qualified graph ready for use.
    for enabled in (True, False, False, True):
        model.release_graphs()
        if not enabled:
            with graph_request(allow_replay=False):
                eager.append(_trial(run, device))
            continue
        with count_replays() as count:
            replay.append(_trial(run, device))
        if not count[0] or not all(_matches(ref, _snapshot(run(i))) for i, ref in enumerate(expected)):
            return False
    _LOG.info("%s CUDA graph trials (total, steady ms): eager %s replay %s", model.variant.ref, eager, replay)
    return all(max(a[j] for a in replay) < (1 - _MIN_SAVING) * min(b[j] for b in eager) for j in (0, 1))


def _measure(model: Model, key: MeasuredKey, call: object, inputs: BenchInputs) -> bool:
    """The process GPU lock isolates the trial. A failed trial must never enable a new route."""
    device = model._device  # noqa: SLF001 - active inference device
    runtime = (*defaults.host_runtime(device), tuple(sorted(model.backend.kernels)), model.backend.weights)
    profiles = model._tuned_graphs  # noqa: SLF001 - per-instance profiles, never written to disk
    previous = profiles.get(key)
    if previous == runtime:
        return defaults.allows(model, call)
    if previous is None and len(profiles) >= _LIMIT:
        return False
    profiles[key] = runtime
    keep = False
    try:
        if defaults.allows(model, call):
            keep = _compare(model, inputs)
            # A local rejection takes precedence over a prediction from another GPU.
            rejected = model._rejected_graphs  # noqa: SLF001 - bounded like the local approvals
            if keep:
                rejected.pop(key, None)
            elif key in defaults.APPROVED:
                if len(rejected) >= _LIMIT:
                    del rejected[next(iter(rejected))]
                rejected[key] = runtime
        return keep
    finally:
        if not keep:
            if previous is None:
                del profiles[key]
            else:
                profiles[key] = previous
            model.release_graphs()


def _tune(model: Model, request: Callable[[], BenchInputs]) -> bool:
    """Benchmark only supported image calls on a graph-capable runner."""
    runner = model._runner  # noqa: SLF001 - graph support is a runner capability
    portable = model.backend.mode == "portable" and getattr(runner, "tune_portable_graphs", False)
    if (
        (model.backend.mode != "kernels" and not portable)
        or model.weights is not None
        or (model.options and model.options != {"cuda_graphs": True})
        or not hasattr(runner, "release_graphs")
        or hasattr(runner, "_ff_eager")
    ):
        return False
    inputs = request()
    call = _workload(model.card.task, inputs)
    if call is None or (
        not isinstance(call, np.ndarray)
        and not _is_pil(call)
        and not isinstance(call, defaults.TiledImage)
        and any(not isinstance(x, torch.Tensor) for x in (*inputs[0], *inputs[1].values()))
    ):
        return False
    key = defaults._workload_key(model, call, model._device)  # noqa: SLF001 - same signature as public calls
    return key is not None and _measure(model, key, call, inputs)


def tune(model: Model, height: int, width: int) -> bool:
    """Use the benchmark request for a synthetic image of this size."""
    return _tune(model, lambda: bench_inputs(model, BenchSize(height, width, 1)))


def tune_request(model: Model, inputs: BenchInputs) -> bool:
    """Calibrate a supported image call on the same runner, using the public call's exact key."""
    return _tune(model, lambda: inputs)
