"""Task-agnostic loading: model ids, backends (`portable` / `kernels` / `auto`), precision, devices and options.

Every task package (`fastforks.stereo`, `fastforks.depth`, ...) exposes the same `load`, `list_models` and
`model_card`; they call `load_model`, `list_models` and `model_card` here with their task name and their `Model`
subclass, which adds the task's call signature and result type.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import logging
import math
import os
import platform
import re
import sys
import threading
import time
import warnings
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar, cast, get_args

from fastforks._core import arrays, forked, mps, registry, warmup
from fastforks._core.arguments import bind_error
from fastforks._core.cards import Dtype, planned_reason, require_available
from fastforks._core.checkpoint import mismatch_details, read_cold, torch_mismatch
from fastforks._core.compat import add_note
from fastforks._core.deferred_init import deferred_init, torch_defaults
from fastforks._core.errors import (
    ArgumentError,
    BackendUnavailableError,
    CardError,
    CheckpointMismatchError,
    InputError,
    KernelUnavailableError,
    MissingDependencyError,
    OptionsError,
    UnknownOptionError,
    WeightsError,
    install_hint,
)
from fastforks._core.files import stamped
from fastforks._core.image import late_ranges, to_rgb_batch
from fastforks._core.kernels import (
    begin_call,
    checked,
    cuda_device,
    default_gpu,
    driver_with_gpu,
    idle_for_scratch,
    torch_remedy,
)
from fastforks._core.lazy import after_import, lazy
from fastforks._core.nan_check import NanCheck
from fastforks._core.outputs import NumpyOutputs
from fastforks._core.runner import Context, Runner, RunnerFallback
from fastforks._core.shared_memory import drop_files, files_make_way, hidden_room, make_room
from fastforks._core.sizes import SizeRange, size_range
from fastforks._core.tasks import spec
from fastforks._core.torch_ops import Ops, ops_of, swapped
from fastforks._core.upload import to_device
from fastforks.shared import sdpa
from fastforks.shared.cuda_graphs import (
    count_replays,
    frozen_settings,
    graph_replay_allowed,
    graph_request,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    import numpy as np
    import torch

    from fastforks._core.cards import Commercial, Mode, ModelCard, Tier, Variant
    from fastforks._core.compat import Self
    from fastforks._core.export import SizeBounds
    from fastforks._core.image import ImageLike
    from fastforks.shared.host_blocks import HostBlocks
else:
    torch = lazy("torch")

_KERNELS_DEVICE: list[
    torch.device
] = []  # the one CUDA device `kernels` runs on in this process (kernel state is global)
_KERNELS_DEVICE_LOCK = threading.Lock()

ModeArg = Literal["portable", "kernels", "auto"]

_FORKED = False  # this process is a `fork()` child (set by the at-fork hook below)


def _mark_forked() -> None:
    global _FORKED  # noqa: PLW0603
    _FORKED = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_mark_forked)


class ReadOnlyDict(Mapping[str, Any]):
    """A read-only `dict` copy (`model.options`, every result's `options`) that pickles and deep-copies.

    `MappingProxyType` does neither, so results could not leave a worker process, be cached or `torch.save`d.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any] = MappingProxyType({}), /, **changes: Any) -> None:  # noqa: ANN401
        """Copy `data`, with `changes` set."""
        self._data = {**data, **changes}

    def __getitem__(self, key: str) -> Any:  # noqa: ANN401 - an option value
        """The value of `key`."""
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        """The keys."""
        return iter(self._data)

    def __len__(self) -> int:
        """Number of entries."""
        return len(self._data)

    def __repr__(self) -> str:
        """As the dict's."""
        return repr(self._data)

    def __reduce__(self) -> tuple[type[ReadOnlyDict], tuple[dict[str, Any]]]:
        """Pickle / copy as the class around a plain dict."""
        return type(self), (self._data,)


@dataclass(frozen=True)
class Backend:
    """What actually ran.

    Attributes:
        mode: `"portable"` (plain PyTorch) or `"kernels"` (custom kernels).
        device: Device string, e.g. `"cuda:0"`; `"mlx"` for the Apple MLX backend (`load(..., device="mlx")`).
        dtype: Main compute dtype.
        kernels: Kernel libraries used by `kernels`, as `name@build:target`. A library may hand single geometries it
            does not support to PyTorch; those are counted in `fastforks._core.kernels.fallbacks()`.
        checkpoint: The user's weight files of `load(weights=...)` as `path:size:mtime_ns`, in the variant's order;
            empty for the variant's recorded weights. Omitted from repr to keep result displays compact. Results and
            embeddings of two checkpoints compare unequal.
        library: The fastforks version that produced the result (provenance: not part of `==` or `repr`).
        weights: SHA-256 of the variant's recorded weight files, in load order; empty with `load(weights=...)`, whose
            files `checkpoint` names (provenance: not part of `==` or `repr`). Kernel versions are in `kernels`.
    """

    mode: Literal["portable", "kernels"]
    device: str
    dtype: Dtype
    kernels: tuple[str, ...] = ()
    checkpoint: tuple[str, ...] = field(default=(), repr=False)
    library: str = field(default="", compare=False, repr=False)
    weights: tuple[str, ...] = field(default=(), compare=False, repr=False)


# results `torch.save`d by users load with weights_only (registered when torch is imported: MLX runs need no torch)
after_import("torch", lambda: sys.modules["torch"].serialization.add_safe_globals([ReadOnlyDict, Backend]))

MLX = "mlx"  # `load(..., device="mlx")`: the Apple MLX backend (`fastforks._core.mlx`), not a `torch.device`

# Calls on CUDA (and MPS) devices run one at a time per process: some runners set process-global torch state around
# their GEMMs and attention (portable: `torch.backends.cuda.matmul.allow_fp16_accumulation`; the
# SDPA backend switches of `torch.nn.attention.sdpa_kernel`); two calls in parallel threads would see each other's
# settings and return different outputs (FoundationStereo kernels: up to ~1 px). Apple MPS calls take the same lock:
# PyTorch's MPS backend does not encode commands from several threads safely, and `mps._quiet_nd_padding` uses the
# process-global `warnings.catch_warnings()`. Reentrant: a model may call another one.
_GPU_CALLS = threading.RLock()


@contextlib.contextmanager
def _cudnn_as_tested(*, deterministic: bool) -> Generator[None]:
    """Set cuDNN's process-wide switches for one CUDA call (restored after; under `_GPU_CALLS`).

    `benchmark`, on in many scripts, is off: its trials cannot run inside a CUDA graph's capture.
    `deterministic`: cuDNN's default transposed-conv algorithms accumulate with atomics, and the GRU / cost-volume
    families amplify the last-bit differences (portable IGEV++ fp32 at Middlebury-H: up to 16 px max, 0.0017 px mean
    between two calls on the same input).
    """
    cudnn = torch.backends.cudnn
    old = cudnn.benchmark, cudnn.deterministic
    cudnn.benchmark, cudnn.deterministic = False, deterministic or old[1]
    try:
        yield
    finally:
        cudnn.benchmark, cudnn.deterministic = old


@functools.cache
def _warn_no_graphs(setting: str) -> None:
    logging.getLogger("fastforks").warning("%s is set: models run without CUDA graphs, small ones slower", setting)


def _drop_trace_frames(error: BaseException) -> None:
    """Free the torch frames of a failed compiled call now, keeping torch's dispatch key set as it is.

    AOT autograd holds python dispatcher guards in frame locals. Freed later with the traceback (a caught error, a
    notebook's last exception), they set the PythonDispatcher key again: every later op of the process raises
    "PythonDispatcherTLS was not set" (torch 2.14). Clearing torch's frames under a key-set guard runs them here
    instead; the traceback keeps its lines, and user frames keep their locals.
    """
    torch_dir = str(Path(torch.__file__).parent) + os.sep  # frames of torch itself
    seen: set[int] = set()
    todo: list[BaseException | None] = [error]
    with torch._C._PreserveDispatchKeyGuard():  # noqa: SLF001
        while todo:
            e = todo.pop()
            if e is None or id(e) in seen:
                continue
            seen.add(id(e))
            tb = e.__traceback__
            while tb is not None:
                if tb.tb_frame.f_code.co_filename.startswith(torch_dir):
                    with contextlib.suppress(RuntimeError):  # a frame still running
                        tb.tb_frame.clear()
                tb = tb.tb_next
            todo += [e.__cause__, e.__context__]


def _call_error(
    fn: Callable[..., Any], model: object, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ArgumentError | None:
    """An `ArgumentError` (with a did-you-mean) if the arguments do not bind to `fn`'s signature, else `None`.

    Only called after a `TypeError`, so a successful call pays nothing for it.
    """
    return bind_error(fn, f"{type(model).__name__}(...)", (model, *args), kwargs, skip=1)


def _note_shapes(model: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> None:  # noqa: ANN401 - or `Calls`
    """AMD GPUs: whether the inputs have new shapes, whose first call may run PyTorch kernels for the first time."""
    if "torch" not in sys.modules or not torch.version.hip or model._device.type != "cuda":  # noqa: SLF001
        return
    inputs = (*args, *kwargs.values())
    shapes = tuple(tuple(s) if (s := getattr(x, "shape", None)) is not None else type(x) for x in inputs)
    if shapes not in model._shapes:  # noqa: SLF001
        model._shapes.add(shapes)  # noqa: SLF001
        model._new_shapes = 2  # noqa: SLF001 - some calls have two sessions: the encoder and the head


def _typo_checked(fn: Callable[..., Any]) -> Callable[..., Any]:
    """`fn` (a model's `__call__`) with a keyword typo reported as `ArgumentError`; nothing runs on the success path.

    The call runs inside `late_ranges`: the value-range check of float CUDA images does not stop the host before the
    network is queued. `outputs=` (`"torch"` / `"numpy"`, default `fastforks.set_outputs`) picks the container of the
    result (`fastforks._core.arrays`).
    """

    @functools.wraps(fn)
    def call(self: Model, *args: Any, outputs: arrays.Outputs | None = None, **kwargs: Any) -> Any:  # noqa: ANN401
        if forked.mlx_lost and self.backend.device == MLX:  # before anything can touch Metal (a segfault there)
            forked.check_mlx(self.variant.ref)
        kind = arrays.resolve_outputs(outputs)
        _note_shapes(self, args, kwargs)
        out, again = None, False
        try:
            with late_ranges(), contextlib.nullcontext() if self.__dict__.get("_arrays") else torch_defaults():
                out = fn(self, *args, **kwargs)
        except TypeError as e:
            if isinstance(e, ArgumentError):
                raise
            err = _call_error(fn, self, args, kwargs)
            if err is None:
                raise
            raise err from e
        except Exception as e:
            again = _gpu_full(e) and hidden_room(self._device) > 0
            if not again:
                if getattr(self, "_mps_fallback", None) is None or not _mlx_call_failed(e):
                    raise
                _fall_back_to_mps(self, e)
                out = fn(self, *args, **kwargs)
        if again:  # after the `except` block: its traceback holds the tensors of the failed call
            self._release()
            make_room(self._device)
            with late_ranges(), torch_defaults():
                out = fn(self, *args, **kwargs)
        return self._finish(out, kind)

    return call


_NVML_ASSERT = "NVML_SUCCESS == r INTERNAL ASSERT"  # out of memory on a Jetson, see `_jetson_full`
_GPU_FULL = re.compile(rf"metal::malloc|insufficient memory|out ?of ?memory|{_NVML_ASSERT}", re.IGNORECASE)


_GPU_FULL_ADVICE = (
    "fastforks: not enough free GPU memory for this input. Pass a smaller input or fewer images per call, call "
    "model.release_graphs(), or set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before the start"
)


_WINDOWS_KEEPS = 1 << 30  # bytes of a GPU that Windows, the desktop and the driver take for themselves


def _gpu_full(e: Exception) -> bool:
    """Whether `e` is an out-of-memory error of CUDA (a Jetson's too), MPS or Metal."""
    return isinstance(e, RuntimeError) and _GPU_FULL.search(f"{type(e).__name__}: {e}") is not None


def _raise_jetson_full(e: Exception) -> None:
    """Raise the out-of-memory error that `e` stands for on a Jetson, if it does.

    Its driver has no NVML: PyTorch, about to report an allocation that does not fit, trips over its own NVML query and
    raises a plain `RuntimeError` that asks for a bug report.
    """
    if not isinstance(e, RuntimeError) or _NVML_ASSERT not in str(e):
        return
    msg = (
        "CUDA out of memory: not enough free memory for this input (a Jetson's GPU shares it with the system). Pass a "
        "smaller input or fewer images per call, or call model.release_graphs()"
    )
    # not kept in a variable: a frame that holds its own error is a cycle, which keeps the failed call's tensors
    raise torch.OutOfMemoryError(msg) from e


def _mlx_call_failed(error: BaseException) -> bool:
    """Whether a call failed where PyTorch MPS may not: an op the MLX translation lacks, or Metal out of memory."""
    graph = sys.modules.get("fastforks.shared.mlx_graph")
    seen: set[int] = set()
    e: BaseException | None = error
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if graph is not None and isinstance(e, graph.UnsupportedOp):
            return True
        if isinstance(e, MemoryError) or (isinstance(e, RuntimeError) and _GPU_FULL.search(str(e))):
            return True
        e = e.__cause__
    return False


def _fall_back_to_mps(model: Model, error: Exception) -> None:
    """Turn `model`, an MLX port that `mode="auto"` chose for Apple MPS, into its PyTorch MPS load after `error`.

    The MLX port exports per input signature at the first call, so an op without a translation or a size that does
    not fit shows up there, not in `load`, for a caller who never asked for MLX. `auto` is the mode that chooses and
    logs: one warning, then this and later calls run on PyTorch MPS (`backend` says so). Explicit MLX loads
    (`device="mlx"`) carry no fallback and raise.

    Raises:
        Exception: `error`, if PyTorch MPS cannot load the model either (its error is the cause).
    """
    with _GPU_CALLS:
        build = model.__dict__.get("_mps_fallback")
        if build is None:  # another thread fell back while this one waited
            return
        logging.getLogger(f"fastforks.{model.card.task}").warning(
            "%s: the MLX port that mode='auto' chose failed on this input (%s: %s); using PyTorch MPS for this and "
            "later calls (mode='portable' or FASTFORKS_MLX=0 loads PyTorch MPS from the start)",
            model.variant.ref,
            type(error).__name__,
            str(error).strip().split("\n", 1)[0][:200],
        )
        model.__dict__["_mps_fallback"] = None  # one attempt; a second failure raises as it is
        importlib.import_module("fastforks._core.mlx").mx.clear_cache()  # hand MLX's free buffers back to Metal
        try:
            torch_model = build()
        except Exception as e:
            raise error from e
        model.__dict__.clear()
        model.__dict__.update(torch_model.__dict__)


def _results_to(out: object, device: torch.device) -> object:
    """A result, tensor, or list / tuple / dict of them moved to `device`; anything else unchanged."""
    if isinstance(out, NumpyOutputs) or arrays.is_tensor(out):
        return out.to(device)
    if isinstance(out, dict):
        return {k: _results_to(v, device) for k, v in out.items()}
    if isinstance(out, list | tuple):
        moved = [_results_to(o, device) for o in out]
        kind = cast("Any", type(out))  # list, tuple or a named tuple class
        return kind(*moved) if hasattr(out, "_fields") else kind(moved)  # a named tuple takes fields
    from fastforks.stereo.calibrated import StereoResult  # noqa: PLC0415 - keep stereo off the shared import path

    return out.to(device) if isinstance(out, StereoResult) else out


_Fn = TypeVar("_Fn", bound="Callable[..., Any]")
_Result = TypeVar("_Result")


def eager_in_compile(fn: _Fn) -> _Fn:
    """`fn`, run eagerly (untraced) when it is called inside a `torch.compile` trace.

    `torch.compiler.disable` imports `torch._dynamo`, so the disabled function is made only once dynamo is imported
    (~1 s, `after_import`), not at the import of the caller's module.
    """
    disabled: Callable[..., Any] | None = None

    def arm() -> None:
        nonlocal disabled
        disabled = torch.compiler.disable(fn)

    after_import("torch._dynamo", arm)

    @functools.wraps(fn)
    def call(*a: Any, **k: Any) -> Any:  # noqa: ANN401 - the wrapped function's own signature
        return disabled(*a, **k) if disabled is not None and torch.compiler.is_compiling() else fn(*a, **k)

    return cast("_Fn", call)


def constant_in_compile(fn: _Fn) -> _Fn:
    """`fn`, marked for `torch.compile` / `torch.export` as returning a constant (`assume_constant_result`).

    The mark is an attribute set on `fn` itself, so it is set once `torch._dynamo` is imported (by any tracing caller),
    not at the import of the caller's module.
    """
    after_import("torch._dynamo", lambda: torch.compiler.assume_constant_result(fn))
    return fn


def _kernels_entry_points(runner: Runner) -> None:
    """Wrap the kernels runner's entry points: deferred output checks, and a clean graph break in `torch.compile`.

    Each call runs under `checked` (the overflow fallback of `flash_hacc.Flash64`: one sync per call while a
    launcher probes, else none). Dynamo would otherwise trace into the kernel launchers (RecursionError, then a silent
    eager run); outside a trace the check costs one `is_compiling()` call.
    """
    base = type(runner)

    def opaque(name: str) -> Callable[..., Any]:
        eager = getattr(base, name)

        @functools.wraps(eager)
        def run(self: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401 - the runner's bound method
            return checked(eager, self, *a, **k)

        disabled: Callable[..., Any] = run

        def arm() -> None:
            nonlocal disabled
            disabled = torch.compiler.disable(run)

        after_import("torch._dynamo", arm)  # not imported at load: dynamo's first import costs ~1 s

        @functools.wraps(eager)
        def call(self: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401 - the runner's bound method
            return disabled(self, *a, **k) if torch.compiler.is_compiling() else run(self, *a, **k)

        return call

    names = {"__module__": base.__module__, "__qualname__": base.__qualname__}
    runner.__class__ = type(base.__name__, (base,), names | {name: opaque(name) for name in base.compiled_methods})


def _listwise(fn: Callable[..., Any], images: int, per_input: tuple[str, ...]) -> Callable[..., Any]:
    """`fn` (a model's `__call__`) with list in, list out.

    A list of images (pair tasks: two equal-length lists) runs one call per image and returns the list of results.
    A `per_input` argument given as a `list` is one item per image (the same length; item `i` goes with image `i`);
    given as anything else (a tuple, an array, a tensor) it is one value shared by every call, as are all other
    arguments. So `boxes=[b0, b1]` is per image, `boxes=(b0, b1)` is shared.
    A model with a `_list_call(images, **options)` may answer the whole list in fewer calls (`None`: it does not).
    """
    sig = inspect.signature(fn)
    names = list(sig.parameters)[1 : 1 + images]
    _seq = (list, tuple)

    @functools.wraps(fn)
    def call(self: object, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - the signature of `fn`
        if not any(isinstance(a, _seq) for a in (*args[:images], *(kwargs.get(n) for n in names))):
            return fn(self, *args, **kwargs)
        bound = sig.bind(self, *args, **kwargs).arguments
        lists = [bound.get(n) for n in names]
        n = len(lists[0]) if isinstance(lists[0], _seq) else -1
        if not all(isinstance(x, _seq) and len(x) == n for x in lists) or n == 0:
            got = ", ".join(
                f"{len(x)} {k}" if isinstance(x, _seq) else f"one {k}" for k, x in zip(names, lists, strict=True)
            )
            msg = f"give each image input as one image or all as non-empty lists of the same length (got {got})"
            raise InputError(msg)
        split = {}
        for k in per_input:
            v = bound.get(k)
            if isinstance(v, list):
                if len(v) != n:
                    msg = f"{k}= as a list needs {n} items, one per image (a tuple is shared), got {len(v)}"
                    raise InputError(msg)
                split[k] = v
        rest = {k: v for k, v in bound.items() if k != "self" and k not in names and k not in split}
        seqs = cast("list[Sequence[Any]]", lists)
        together = getattr(self, "_list_call", None) if images == 1 and n > 1 and not split else None
        if together is not None and (results := together(seqs[0], **rest)) is not None:
            return results
        return [fn(self, *(x[i] for x in seqs), **rest, **{k: v[i] for k, v in split.items()}) for i in range(n)]

    return call


class Model:
    """Base of the loaded-model classes of all tasks (`StereoModel`, `DepthModel`, ...).

    Not an `nn.Module`: calls take images of any supported type and size and handle the task's pre- and
    post-processing; the task class's `module()` is the model as an `nn.Module` for `torch.compile` / `torch.export`.

    An instance is not reentrant: calls from several threads are serialised. Calls on CUDA devices are serialised
    across all models of the process (they set process-global torch flags); CPU calls of different instances run in
    parallel.

    Attributes:
        card: The model family's card.
        variant: The loaded variant.
        backend: The backend every call runs on.
        options: Load options that differ from the validated defaults.
        device: The device results come back on: the one of `load(device=...)`. An MLX model (`backend.device ==
            "mlx"`) keeps its inputs on the CPU: `device` is `cpu` for `device="mlx"` and `mps` where a load on Apple
            MPS took the MLX port.
        weights: The user's files of `load(weights=...)` (not hash-checked; the golden parity does not apply), or
            `None` for the variant's recorded weights.
    """

    _list_images: ClassVar[int] = 0
    """Image arguments a list of images may replace (1 single-image, 2 pair tasks; 0: none, see `_listwise`)."""
    _per_input: ClassVar[tuple[str, ...]] = ()
    """Call arguments that come one per image (`_listwise`)."""

    def __init_subclass__(cls, **kwargs: Any) -> None:  # noqa: ANN401
        """Wrap a `__call__` defined by a subclass (see `_listwise`, `_typo_checked`)."""
        super().__init_subclass__(**kwargs)
        if (fn := cls.__dict__.get("__call__")) is not None:
            if cls._list_images:
                fn = _listwise(fn, cls._list_images, cls._per_input)
            cls.__call__ = _typo_checked(fn)  # ty: ignore[invalid-assignment]

    def __init__(self, runner: Runner, backend: Backend, options: Mapping[str, Any]) -> None:
        """Wrap a runner (built by `load_model`)."""
        self.card = runner.ctx.card
        self.variant = runner.ctx.variant
        self.backend = backend
        self.options: Mapping[str, Any] = ReadOnlyDict(options)
        self._arrays = runner.arrays == "numpy" and runner.ctx.device is arrays.HOST  # computes on NumPy arrays
        self.device = "cpu" if self._arrays else runner.ctx.device
        self.weights = runner.ctx.user_weights
        self._runner = runner
        self._streamed_blocks: list[HostBlocks] = []
        self._torch_ops: Ops = {}  # `kernels` on CUDA: the torch functions its libraries replace during a call
        self._lock = threading.Lock()
        self._pid = os.getpid()  # loaded in this process; see `_warn_if_forked`
        self._fork_warned = False
        self._calls, self._spill_warned = 0, False  # see `_warn_if_spilled`
        self._shapes: set[tuple[object, ...]] = set()  # AMD GPUs: of the inputs so far, see `_note_shapes`
        self._new_shapes = 2  # sessions that run with `idle_for_scratch`
        self._graph_settings: tuple[bool | str, ...] = ()
        self._nan_check = NanCheck(self.variant.ref, self.card.task)
        self._fits: int | None = None  # pixels of one step after an out-of-memory error; see `_steps`
        self._min_size = 0  # the documented minimum (`size_range().reject_below`), read on the first call
        self._result_device: torch.device | None = None  # set when an MLX port stands in for Apple MPS
        if backend.mode == "kernels" and backend.device != MLX:  # MLX runners hold no PyTorch graph to break
            _kernels_entry_points(runner)

    @property
    def device(self) -> torch.device:
        """The device results come back on (see the class docstring); a `torch.device` once torch is imported.

        Without torch (an MLX run, `fastforks._core.arrays`) a `Device` of the same name, equal to the torch one.
        """
        return arrays.device(self._device_name)

    @device.setter
    def device(self, device: torch.device | str) -> None:
        self._device_name = str(device)

    @property
    def _device(self) -> torch.device:
        """Where the runner takes its inputs: `device`, the CPU when an MLX port stands in for Apple MPS, or `HOST`.

        `HOST` (`fastforks._core.arrays`): the runner takes NumPy arrays (`Runner.arrays`).
        """
        if self.__dict__.get("_arrays"):
            return cast("torch.device", arrays.HOST)
        return self.device if getattr(self, "_result_device", None) is None else torch.device("cpu")

    def _move_result(self, result: _Result) -> _Result:
        """Move a result from an MLX runner to the MPS device requested at load time."""
        device = getattr(self, "_result_device", None)
        return result if device is None else cast("_Result", _results_to(result, torch.device(str(device))))

    def _finish(self, result: _Result, kind: arrays.Outputs) -> _Result:
        """A call's result in the container `kind`: NumPy arrays, or torch tensors on `device`."""
        if kind == "numpy":
            if self.card.task == "stereo":  # its result keeps the maps in views, which `convert` does not see
                from fastforks.stereo.calibrated import views_to_numpy  # noqa: PLC0415 - stereo only

                result = cast("_Result", views_to_numpy(result))  # ty: ignore[invalid-argument-type]
            return cast("_Result", arrays.convert(result, "numpy"))
        if self.__dict__.get("_arrays"):  # an array runner's result as tensors, on MPS where it stands in for it
            device = getattr(self, "_result_device", None)
            out = arrays.convert(result, "torch", device)
            if self.card.task == "stereo":  # its views hold NumPy maps after a plain call: tensors like every task
                from fastforks.stereo.calibrated import host_views_to_torch  # noqa: PLC0415 - stereo only

                out = host_views_to_torch(out, None if device is None else torch.device(str(device)))
            return cast("_Result", out)
        return self._move_result(result)

    def __repr__(self) -> str:
        """Model ref, backend and the user's weight files, if any."""
        mine = "" if self.weights is None else f", weights={', '.join(map(str, self.weights))!r}"
        return f"{type(self).__name__}({self.variant.ref!r}, {self.backend}{mine})"

    def __reduce__(self) -> tuple[Any, ...]:
        """Refuse to pickle (or copy): a model holds device memory, locks and compiled state; load one per process."""
        msg = (
            f"a fastforks model cannot be pickled or copied: load the model in each worker: "
            f"fastforks.{self.card.task}.load({self.variant.id!r}) (results pickle)"
        )
        raise TypeError(msg)

    def module(self) -> torch.nn.Module:
        """The network as an `nn.Module` for `torch.compile` / `torch.export` (inputs and outputs: the task's runner).

        Some submodules may be per-instance subclasses of their original class (fastforks overrides their `forward`
        without a reference cycle): `isinstance`, `state_dict`, `torch.save` and export work as usual, but exact type
        checks (`type(m) is nn.Conv2d`, dicts keyed by `type(m)`) need `fastforks.base_type(m)`.

        Raises:
            BackendUnavailableError: The backend has no exportable module (e.g. `kernels`).
        """
        try:
            return self._runner.module().eval()  # export traces no training-mode branches, whatever the runner built
        except NotImplementedError as e:
            msg = f"{self.variant.ref} ({self.backend.mode}) has no exportable module: {e}"
            raise BackendUnavailableError(msg) from e

    def _prepare_compile_networks(self) -> None:
        """Disable gradients for the exported module or the networks of a pipeline's compiled stages."""
        runner = self._runner
        try:
            self.module().requires_grad_(requires_grad=False)
        except BackendUnavailableError:
            if runner.compiled_methods == Runner.compiled_methods:
                raise
            for network in runner.networks():
                network.eval().requires_grad_(requires_grad=False)

    def compile(self, **kwargs: Any) -> Self:  # noqa: ANN401 - `torch.compile`'s keyword arguments
        """Compile the portable network in place with `torch.compile`; later calls keep the normal high-level API.

        The runner's entry points (`Runner.compiled_methods`: the network call with its precision and, for stereo,
        padding and cropping; segmentation's labels-only call; the multi-view per-scene steps; promptable
        segmentation's image encoder and prompt decoder) are compiled; reading the images and building the result stay
        eager. The first call of each input size compiles (seconds to minutes); other sizes recompile. Like
        `nn.Module.compile`, it returns the same object, and a second `compile()` replaces the first (new arguments).

        If the first call of an entry point fails in `torch.compile` (a dynamo / inductor error, e.g. an unsupported
        op or no C compiler), the model is eager again and the error is re-raised with a note saying so; errors of
        later calls (another input size) are raised as they are, and the model stays compiled.

        Args:
            **kwargs: Passed to `torch.compile` (`fullgraph`, `mode`, `dynamic`, `backend`, ...).

        Returns:
            `self`.

        Raises:
            BackendUnavailableError: The backend has no compilable entry points or networks.
        """
        require_available(self.variant, "compile")
        if self.backend.mode != "portable":
            msg = f"{self.variant.ref} ({self.backend.mode}): only the portable backend compiles (kernels are opaque)"
            raise BackendUnavailableError(msg)
        from torch._dynamo.exc import TorchDynamoException  # noqa: PLC0415 - dynamo is slow to import

        with self._lock:  # no call runs during the swap; two compile() calls do not both wrap
            runner = self._runner
            base: type[Runner] = getattr(runner, "_ff_eager", type(runner))  # a repeat compile() replaces the first
            runner.__class__ = base
            self._prepare_compile_networks()
            ref = self.variant.ref
            compiled = {name: torch.compile(getattr(runner, name), **kwargs) for name in base.compiled_methods}
            untried = set(compiled)  # entry points whose first compiled call has not succeeded yet

            def forward(name: str) -> Callable[..., Any]:
                eager = getattr(base, name)

                def call(self: Any, *a: Any, **k: Any) -> Any:  # noqa: ANN401 - the compiled bound method
                    if torch.compiler.is_compiling():  # called from another compiled entry point: trace it inline
                        return eager(self, *a, **k)
                    try:
                        out = compiled[name](*a, **k)
                    except TorchDynamoException as e:
                        _drop_trace_frames(e)
                        if name in untried:
                            self.__class__ = base  # under the model lock: calls run in `_session`
                            add_note(e, f"fastforks: {ref} runs eager again; compile() retries with other arguments")
                        raise
                    except BaseException as e:
                        _drop_trace_frames(e)
                        raise
                    untried.discard(name)
                    return out

                return call

            namespace = {name: forward(name) for name in compiled} | {"_ff_eager": base}
            runner.__class__ = type(base.__name__, (base,), namespace)
        return self

    def warmup(self, sizes: Sequence[tuple[int, int]], *, views: int = 8) -> Self:
        """Call the model with synthetic inputs of each size, so that the first real call of a size is warm.

        The first call of an input size pays one-time costs: on `device="mlx"` the graph is exported, translated and
        tuned (0.1 s to minutes, see `docs/plans/mlx-sweep.md`; `FASTFORKS_MLX_PLAN_CACHE=<dir>` keeps that work on
        disk for the next process); on CUDA a graph is captured and timed over about 15 calls; `compile()` compiles.
        Calling this at start-up moves that cost out of the first request. The inputs are those of `fastforks bench` (a
        textured image or stereo pair, a centre point prompt, `views` views for multi-view models); the outputs are
        discarded. A model whose network input does not depend on the image size (a classifier's fixed resize) needs one
        size.

        Args:
            sizes: `(height, width)` image sizes in pixels, in this order. On CUDA each runs for 15 calls or 5 seconds.
            views: Views per scene for multi-view models.

        Returns:
            `self`.
        """
        from fastforks._core.bench import WARMUP, BenchSize, bench_inputs, warm_up  # noqa: PLC0415 - not for inference

        for height, width in sizes:
            args, kwargs = bench_inputs(self, BenchSize(int(height), int(width), views))
            cuda = self._device.type == "cuda"
            with torch.inference_mode():
                warm_up(
                    functools.partial(self, *args, **kwargs),
                    functools.partial(torch.cuda.synchronize, self._device) if cuda else lambda: None,
                    WARMUP if cuda else 1,
                )
        return self

    def size_range(self) -> SizeRange:
        """Input sizes this model accepts: min size, pad multiple, fixed size, and the largest size measured."""
        return size_range(self.variant, self.card)

    def cache_streamed_weights(self, cache_mb: int) -> int:
        """Keep up to `cache_mb` MiB of streamed CUDA transformer weights on the GPU. Return the selected bytes.

        Use after loading a model with `stream=True` and before CUDA graph capture. The next call uploads the
        selected blocks once. Calling again replaces the budget, including a SeedVR2 `keep` setting. Zero
        resumes streaming every block. Models without streamed CUDA blocks return zero.

        This budget covers retained weights only. Leave room for the rest of the model, upload buffers,
        activations and other GPU users. Selecting too much memory can cause a CUDA out-of-memory error.

        Args:
            cache_mb: Maximum weight storage in MiB. Use zero to release cached blocks.
        """
        if not isinstance(cache_mb, int) or isinstance(cache_mb, bool) or cache_mb < 0:
            msg = "cache_mb must be a non-negative integer number of MiB"
            raise ValueError(msg)
        if not self._streamed_blocks:
            return 0
        from fastforks.shared.host_blocks import cache_weights  # noqa: PLC0415 - torch CUDA runners only

        with _GPU_CALLS, self._lock:
            return cache_weights(self._streamed_blocks, cache_mb << 20)

    def tune_cuda_graphs(self, height: int, width: int) -> bool:
        """Deprecated: models choose CUDA graphs by themselves while they run (see `tune_cuda_graphs_for`).

        Args:
            height: Input image height in pixels.
            width: Input image width in pixels.
        """
        from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415 - not needed for inference

        images, kwargs = bench_inputs(self, BenchSize(height, width, 1))
        return self.tune_cuda_graphs_for(*images, **kwargs)

    def tune_cuda_graphs_for(self, *images: Any, **kwargs: Any) -> bool:  # noqa: ANN401 - the model's own arguments
        """Deprecated: models choose CUDA graphs by themselves while they run. Runs the call until that is settled.

        Args:
            *images: The images of an ordinary call.
            **kwargs: Its other arguments.

        Returns:
            Whether the call now replays a graph.
        """
        from fastforks._core.bench import WARMUP  # noqa: PLC0415 - not needed for inference

        msg = "CUDA graphs are chosen automatically: the tune_cuda_graphs methods are removed after 2027-01-20"
        warnings.warn(msg, FutureWarning, stacklevel=2)
        replayed = 0
        for _ in range(WARMUP):
            with count_replays() as count:
                self(*images, **kwargs)
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            replayed = count[0]
        return replayed > 0

    def release_graphs(self) -> None:
        """Free any CUDA graphs and private memory pools held by this runner."""
        # Some runners use graph-owned tensors downstream of the replay, until the inference call ends.
        with _GPU_CALLS if self._device.type == "cuda" else contextlib.nullcontext(), self._lock:
            self._release()

    def _release(self) -> None:
        self._runner.release_graphs()

    def example_inputs(
        self, height: int | None = None, width: int | None = None, *, batch: int = 1
    ) -> tuple[torch.Tensor, ...]:
        """Example inputs of `module()` at this size on the model's device, as the exports trace and check them.

        Synthetic textured RGB float32 `[batch, 3, height, width]` in `[0, 1]`, one per `TaskSpec.inputs` (stereo: a
        pair with an 8 px disparity; the pixels `fastforks bench` uses). Tasks whose `module()` takes transformed inputs
        override this.

        Args:
            height: Image height in pixels; default (with `width`): `size_range().export_size` where the task has one.
            width: Image width in pixels.
            batch: Batch size.

        Returns:
            One tensor per input of `module()`.

        Raises:
            InputError: Only one of `height` and `width` is given, or the task has no default size.
        """
        from fastforks._core.bench import synthetic_image, synthetic_pair  # noqa: PLC0415 - not needed for inference
        from fastforks._core.export import resolve_size  # noqa: PLC0415

        height, width = resolve_size(self, height, width)

        names = spec(self.card.task).inputs
        if names in {("left", "right"), ("image1", "image2")}:  # image pairs: a textured, shifted pair
            views = synthetic_pair(height, width, self._device)
        else:
            views = (synthetic_image(height, width, self._device),) * len(names)
        return tuple(v.expand(batch, -1, -1, -1).contiguous() for v in views)

    def export_onnx(
        self,
        path: str | Path,
        height: int | None = None,
        width: int | None = None,
        *,
        batch: int | tuple[int, int] = 1,
        size_range: SizeBounds | None = None,
    ) -> Path:
        """Write the portable model (`module()`) at a fixed size to ONNX; needs `pip install "fastforks-core[onnx]"`.

        Inputs (named as in `TaskSpec.inputs`; stereo `left`, `right`, else `image`) are `[batch, 3, height, width]`
        float32 as `module()` takes them; the output is named after the variant's main output (`disparity`,
        `inverse_depth`, `logits`, ...). Multi-view: `images` `[batch = views, 3, height, width]` plus the camera inputs
        the model requires, in `TaskSpec.inputs` order; one output per map of `module()`, named as its keys (fixed size
        only). CLIPSeg takes a normalized `image` at 352x352 and a projected text `condition` `[batch, 512]`.
        The graph keeps this model's compute dtype (`load(dtype=...)`); export on the device you will run on.
        Graphs above 2 GB keep their weights in `<path>.data` next to the file.

        Args:
            path: ONNX file to write.
            height: Input height of the exported graph (fixed); default: `size_range().export_size`; required if the
                task has none.
            width: Input width (fixed); default: `size_range().export_size`; required if the task has none.
            batch: Batch size; `(min, max)` makes the batch a dynamic axis (classification, features, detection).
            size_range: `((min_h, min_w), (max_h, max_w))`: make height and width dynamic axes within these bounds
                (traced at `(height, width)`); default: the fixed size.

        Returns:
            `path`.

        Raises:
            BackendUnavailableError: The model runs `kernels` (custom kernels cannot be exported), or `onnx` is missing.
            InputError: The size is below the model's minimum, or only one of height / width is given.
        """
        from fastforks._core.export import export_onnx  # noqa: PLC0415 - optional dependencies

        return export_onnx(self, path, height, width, batch=batch, size_range=size_range)

    def export_tensorrt(
        self,
        path: str | Path,
        height: int | None = None,
        width: int | None = None,
        *,
        batch: int | tuple[int, int] = 1,
        size_range: SizeBounds | None = None,
    ) -> Path:
        """`export_onnx` plus a TensorRT engine build for this GPU; run it with `TensorRTEngine(path)`.

        Needs `pip install "fastforks-core[onnx,tensorrt]"`. The engine only runs on this GPU model and TensorRT
        version.

        Args:
            path: Engine file to write.
            height: Input height of the engine (fixed); default: `size_range().export_size`; required if the task
                has none.
            width: Input width (fixed); default: `size_range().export_size`; required if the task has none.
            batch: Batch size; `(min, max)` makes the batch a dynamic axis (classification, features, detection).
            size_range: `((min_h, min_w), (max_h, max_w))`: a dynamic-shape engine with an optimization profile (min,
                opt = `(height, width)`, max); not faster than a fixed engine, see export.md.

        Returns:
            `path`.

        Raises:
            BackendUnavailableError: The model runs `kernels`, `onnx` / `tensorrt` is missing, or the built engine
                outputs NaN everywhere (usually a TensorRT bug; the engine is removed; use `export_onnx` + onnxruntime).
            InputError: The size is below the model's minimum.
            RuntimeError: TensorRT cannot parse or build the graph.
        """
        from fastforks._core.export import export_tensorrt  # noqa: PLC0415 - optional dependencies

        return export_tensorrt(self, path, height, width, batch=batch, size_range=size_range)

    def _graph_admission(self) -> bool | None:
        """False: no CUDA graphs in this call; None: the graph caches decide per input shape."""
        # `_ff_eager`: the runner's `torch.compile` bridge
        if os.getenv("FASTFORKS_CUDA_GRAPHS", "1") == "0" or hasattr(self._runner, "_ff_eager"):
            return False
        if sys.platform != "linux":
            return None
        settings = frozen_settings(self._runner)
        if isinstance(settings, str):
            _warn_no_graphs(settings)
            return False
        if settings != self._graph_settings:  # the graphs so far froze the old ones
            self._release()
            self._graph_settings = settings
        return None

    @contextlib.contextmanager
    def _session(self) -> Generator[None]:
        """Locks, the CUDA device, inference mode and PyTorch's process-wide settings as the models were tested."""
        if _FORKED:
            self._warn_if_forked()
        if self.__dict__.get("_arrays"):  # NumPy in and out: no torch state to set
            with _GPU_CALLS, self._lock:  # MLX: one Metal stream per process
                yield
            return
        cuda = self._device.type == "cuda"
        on_device = torch.cuda.device(self._device) if cuda else contextlib.nullcontext()
        if cuda:
            warmup.wait(self._device)
        cudnn = _cudnn_as_tested(deterministic=self._runner.deterministic_cudnn) if cuda else contextlib.nullcontext()
        gpu = cuda or self._device.type == "mps" or self.backend.device == MLX  # MLX: one Metal stream per process
        with (
            _GPU_CALLS if gpu else contextlib.nullcontext(),
            self._lock,
            on_device,
            torch_defaults(),
            cudnn,
            sdpa.policy(self._device, self._runner.sdpa_auto),  # SDPA backends without flash (`fastforks.shared.sdpa`)
            swapped(self._torch_ops) if self._torch_ops else contextlib.nullcontext(),
            torch.inference_mode(),
            _no_autocast(self._device),
            graph_request(allow_replay=self._graph_admission()) if cuda else contextlib.nullcontext(),
        ):
            begin_call()
            try:
                with self._scratch() if cuda and torch.version.hip else contextlib.nullcontext():
                    yield
            except Exception as e:
                _raise_jetson_full(e)
                if sys.version_info >= (3, 11) and not hasattr(e, "__notes__") and _gpu_full(e):
                    e.add_note(_GPU_FULL_ADVICE)
                raise
            if cuda and sys.platform == "win32":
                self._warn_if_spilled()
            if cuda and torch.version.hip:
                _keep_amd_speed(self._device)

    def _scratch(self) -> contextlib.AbstractContextManager[object]:
        """AMD GPUs: `idle_for_scratch` for the first sessions with new shapes, not under `torch.compile`."""
        if not self._new_shapes or hasattr(self._runner, "_ff_eager"):
            return contextlib.nullcontext()
        self._new_shapes -= 1
        return idle_for_scratch()

    def _warn_if_spilled(self) -> None:
        """Once per model on Windows, where the driver moves GPU memory to the RAM instead of failing: the card is full.

        Looked up after calls 1, 2, 4, 8, ... only: PyTorch's memory statistics cost up to 0.1 ms.
        """
        self._calls += 1
        if self._spill_warned or self._calls & (self._calls - 1):
            return
        used, total = torch.cuda.memory_reserved(), torch.cuda.get_device_properties(self._device).total_memory
        if used <= total - _WINDOWS_KEEPS:
            return
        self._spill_warned = True
        logging.getLogger(f"fastforks.{self.card.task}").warning(
            "%s: PyTorch holds %.1f of the GPU's %.1f GB. Windows then moves GPU memory to the much slower system RAM "
            "without an error, and calls take several times longer. Pass a smaller input or fewer images per call. "
            "(NVIDIA Control Panel, 'CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback' gives an error instead)",
            self.variant.ref,
            used / 2**30,
            total / 2**30,
        )

    def _warn_if_forked(self) -> None:
        """Once per model: it was loaded in the parent of this `fork()`ed process (TF-3). An MLX model raises."""
        if self.backend.device == MLX:
            forked.check_mlx(self.variant.ref)
        if self._pid == os.getpid() or self._fork_warned:
            return
        self._fork_warned = True
        if self.device.type == "cpu" and torch.get_num_threads() > 1:
            logging.getLogger(f"fastforks.{self.card.task}").warning(
                "%s was loaded before this process was forked: torch's CPU thread pool can deadlock in the child "
                "(libgomp does not survive fork). Load the model inside each worker, start workers with 'spawn', or "
                "call torch.set_num_threads(1) first",
                self.variant.ref,
            )
        elif self._device.type != "cpu":
            logging.getLogger(f"fastforks.{self.card.task}").warning(
                "%s was loaded before this process was forked: a CUDA / MPS context cannot be used in a forked child. "
                "Load the model inside each worker and start workers with 'spawn'",
                self.variant.ref,
            )

    def _check_size(self, x: torch.Tensor) -> None:
        """Raise `InputError` if `x` (`[..., H, W]`) is below the shortest side the card / size probe allow.

        Thin non-square inputs between that and the pad multiple (48x640 for a multiple of 64) are padded, not rejected.
        """
        if not self._min_size:
            r = self.size_range()
            self._min_size = r.reject_below or r.min_size
        if min(x.shape[-2:]) < self._min_size:
            msg = (
                f"{self.variant.ref} needs images of at least {self._min_size} px (H and W), got "
                f"{tuple(x.shape[-2:])}; resize or pad the input (size_range() says what is accepted)"
            )
            raise InputError(msg)

    def _frame(
        self, video: Sequence[ImageLike] | np.ndarray | torch.Tensor, t: int, *, keep_uint8: bool = False
    ) -> torch.Tensor:
        """Frame `t` of a video (a frame sequence, `[T, ...]` array or tensor) as a checked `[1, 3, H, W]` batch."""
        v = video[t]
        if self._device is not arrays.HOST and arrays.is_tensor(v):  # pinned and async: no wait for queued frames
            v = to_device(v, self._device)
        x = to_rgb_batch(cast("ImageLike", v), self._device, keep_uint8=keep_uint8)
        if x.shape[0] != 1:
            msg = f"video frame {t} is a batch of {x.shape[0]} images; pass one image per frame"
            raise InputError(msg)
        self._check_size(x)
        return x

    def _batched(
        self, fn: Callable[..., dict[str, torch.Tensor]], *inputs: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        """`fn` on chunks of `runner.batch` (or `batch_pixels`; `graph_batch` while graphs replay) inputs, concatenated.

        Chunks along dim 0; `None` stays `None`.
        """
        first = next(x for x in inputs if x is not None)
        r = self._runner
        with self._session():
            graphed = r.graph_batch is not None and sys.platform != "linux" and graph_replay_allowed()
            outs = self._steps(
                lambda part: fn(*(None if x is None else x[part] for x in inputs)),
                first.shape,
                r.graph_batch if graphed else r.batch,
            )
        return {k: arrays.cat([o[k] for o in outs]) if len(outs) > 1 else outs[0][k] for k in outs[0]}

    def _steps(self, fn: Callable[[slice], _Result], shape: Sequence[int], step: int | None) -> list[_Result]:
        """`fn` on slices of a batch of `shape` (`[N, ..., H, W]`): `step` inputs each, else as `batch_pixels` allow.

        A slice that does not fit into the GPU memory is halved, and so are the later ones of this model.
        """
        n, area, limit = shape[0], shape[-2] * shape[-1], self._runner.batch_pixels
        step = step or (max(1, limit // area) if limit else n)
        if self._fits is not None:
            step = min(step, max(1, self._fits // area))
        outs: list[_Result] = []
        start = 0
        roomy = False
        while start < n:
            part = slice(start, min(n, start + step))
            try:
                outs.append(fn(part))
            except Exception as e:
                step = part.stop - start
                if step == 1 or not _gpu_full(e):
                    raise
            else:
                start = part.stop
                continue
            # after the `except` block: its traceback holds the tensors of the failed call
            self._release()
            if not roomy and make_room(self._device):  # once per batch: the same step again
                roomy = True
                continue
            step //= 2
            self._fits = step * area
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            logging.getLogger(f"fastforks.{self.card.task}").warning(
                "%s: %d inputs of %d x %d px do not fit into the free GPU memory at once; running %d at a time",
                self.variant.ref,
                part.stop - start,
                *shape[-2:],
                step,
            )
        return outs

    def _check_outputs(
        self,
        out: Mapping[str, Any],
        shapes: Mapping[str, tuple[int, ...]],
        *,
        cast: bool = True,
        produced: Collection[str] = (),
    ) -> dict[str, Any]:  # torch tensors, or NumPy arrays from an array runner
        """Check the runner's maps against the card and the task spec; cast them to the result dtypes.

        Args:
            out: What the runner returned.
            shapes: Expected shape of every map in `out`.
            cast: Return the maps outside the spec's `bool_outputs` as float32 (no copy if they already are); `False`
                returns them unchanged, for callers that reduce a large map first (segmentation logits).
            produced: Card outputs the runner produced outside `out` (e.g. a multi-view `mesh`), counted for the name
                and required checks.

        Returns:
            The maps, cast as asked.

        Raises:
            CardError: The maps are not the card's, miss a required one, have a wrong shape, or are `torch.bool`
                exactly when not in the spec's `bool_outputs` (a runner, card or spec bug, not a user error).
        """
        task = spec(self.card.task)
        outputs, required = self.variant.outputs, task.required
        names = set(out) | set(produced)
        if not names <= set(outputs) or not required & names:
            msg = (
                f"{self.variant.ref}: runner returned {sorted(names)}; card outputs are {list(outputs)}, at least one"
                f" of {sorted(required)} is required"
            )
            raise CardError(msg)
        for k, v in out.items():
            want = shapes[k]
            if tuple(v.shape) != want:
                msg = f"{self.variant.ref}: output {k!r} has shape {tuple(v.shape)}, expected {want}"
                raise CardError(msg)
            if (k in task.bool_outputs) != arrays.is_bool(v):
                want_dtype = "torch.bool" if k in task.bool_outputs else "numbers (torch.bool only for masks)"
                msg = f"{self.variant.ref}: runner returned a {v.dtype} {k}; {k} maps must be {want_dtype}"
                raise CardError(msg)
        self._nan_check(out.values())
        if not cast:
            return dict(out)
        return {k: v if k in task.bool_outputs else arrays.float32(v) for k, v in out.items()}


M = TypeVar("M", bound=Model)


def list_models(  # noqa: PLR0913 - the filters of every task's `list_models`
    task: str,
    filter: str | Sequence[str] = "*",  # noqa: A002 - mirrors timm.list_models
    *,
    exclude_filters: str | Sequence[str] = (),
    commercial: Commercial | None = None,
    tier: Tier | None = None,
    family: str | None = None,
    runnable: bool | None = None,
) -> list[str]:
    """Sorted ids of the installed models of `task`; see `fastforks.list_models` for the arguments.

    Raises:
        OptionsError: `commercial` or `tier` is not one of its allowed values.
    """
    return registry.list_models(
        (task,),
        filter,
        exclude_filters=exclude_filters,
        commercial=commercial,
        tier=tier,
        family=family,
        runnable=runnable,
    )


def model_card(task: str, model: str) -> ModelCard:
    """Card of a model id of `task` (`"s2m2-s"` or `"s2m2-s@1"`).

    `io`, `outputs` and `output_info` are those of the id's variant (e.g. `kind = "affine_invariant"` for
    `da3mono-large`, whose family card says `"metric"`) and `variant_ref` is the resolved `"<id>@<revision>"`; the
    other fields are the family's. `card.contract()` adds the resolved inputs, outputs, options, modes and export
    stages without loading weights.

    Raises:
        ModelNotFoundError: Unknown id or revision.
    """
    return registry.variant_card(*registry.resolve(task, model))


# Families validated on Apple MPS against torch CPU float32 only (no golden on the survey Mac, so apple_mlx.json has
# no run to route by): until it has one, their Mac default stays the torch-free MLX float32 port.
_MLX_UNTIL_ROUTED = frozenset(
    {"mediapipe_face", "mediapipe_hand", "sapiens2", "sapiens2_normal", "sapiens2_pose", "vjepa2", "zipdepth"}
)
_AMPERE = 8  # first GPU generation (compute capability major) with bfloat16 hardware


@functools.cache
def _auto_portable() -> frozenset[str]:
    """Model ids for which `auto` stays on `portable`: the kernels measured no faster (`tools/gen_auto_mode.py`).

    On Windows the list measured there (WDDM launches cost more, which favours the kernels).
    """
    data = json.loads(Path(__file__).with_name("auto_portable.json").read_text(encoding="utf-8"))
    return frozenset((data["windows"] if sys.platform == "win32" else data)["portable"])


@functools.cache
def _apple_mlx() -> Mapping[str, Mapping[str, Any]]:
    """Per model id, where a load on Apple MPS takes the MLX port (`tools/gen_auto_mode.py` documents the keys)."""
    return json.loads(Path(__file__).with_name("apple_mlx.json").read_text(encoding="utf-8"))["models"]


def apple_mlx_passed(ref: str, mode: Mode) -> tuple[Dtype, ...]:
    """The dtypes in which `mode` of the MLX port of `ref` passed its golden check on the reference Mac."""
    return tuple(_apple_mlx().get(ref, {}).get("passed", {}).get(mode, ()))


def _mlx_until_routed(card: ModelCard, variant: Variant) -> bool:
    """Whether the Mac default of `variant` is still MLX float32 although MPS is validated (`_MLX_UNTIL_ROUTED`)."""
    return card.family in _MLX_UNTIL_ROUTED and variant.ref not in _apple_mlx()


def _mlx_float16_default(entry: Mapping[str, Any]) -> tuple[Mode, Dtype] | None:
    """The validated MLX float16 port of a model without a measured `auto` route (MLX float16 is the Apple default)."""
    best = entry.get("mlx_default")
    return (best[0], best[1]) if best and best[1] == "float16" else None


@functools.cache
def _warn_no_mlx() -> None:
    """Say once per process that a faster path is not installed."""
    logging.getLogger("fastforks").warning(
        "Models run through PyTorch on this Mac; most are faster through MLX, which is not installed: %s",
        install_hint("mlx"),
    )


def _mlx_for_mps(
    card: ModelCard, variant: Variant, mode: ModeArg, dtype: Dtype | None, *, cpu_default: bool = False
) -> tuple[Mode, Dtype] | None:
    """`_mlx_route` if the `mlx` package is installed; a warning if it is not and could be."""
    route = _mlx_route(card, variant, mode, dtype, cpu_default=cpu_default)
    if route is None or importlib.util.find_spec("mlx") is not None:
        return route
    if platform.machine() == "arm64":  # no MLX for Intel Macs
        _warn_no_mlx()
    return None


def _mlx_route(
    card: ModelCard, variant: Variant, mode: ModeArg, dtype: Dtype | None, *, cpu_default: bool = False
) -> tuple[Mode, Dtype] | None:
    """The MLX port's `(mode, dtype)` that `mode="auto"` takes for a load on Apple MPS, or None to stay on PyTorch MPS.

    Only `auto` crosses engines, by the measured routes of apple_mlx.json: an explicit `portable` or `kernels` on
    `device="mps"` is PyTorch MPS (`device="mlx"` is the explicit MLX choice). FASTFORKS_MLX=0 disables the routing.
    """
    if mode != "auto" or not card.portable_mlx_dtypes or os.environ.get("FASTFORKS_MLX", "1") == "0":
        return None
    entry = _apple_mlx().get(variant.ref, {})
    if dtype is None:
        best = entry.get("auto") or _mlx_float16_default(entry)
        if best is None and cpu_default:  # the default of a family without a measured route (see `cpu_default`)
            # a port without float32 (marigold-v2: bfloat16) takes its validated run
            best = ("portable", "float32") if "float32" in card.portable_mlx_dtypes else entry.get("mlx_default")
        return (best[0], best[1]) if best else None
    mlx_mode = entry.get("dtypes", {}).get(dtype)
    if mlx_mode is None and dtype == "float16":
        mlx_mode = entry.get("mlx", {}).get("float16")  # MLX float16 is the default on Apple silicon
    metal_dtype = card.kernels_dtype_on(arrays.device("mps")) if card.mps_kernel_libs else None
    if mlx_mode is None and dtype not in card.portable_mps_dtypes and dtype != metal_dtype:
        # When MPS has no implementation at the requested precision, a passing MLX run stands on its own.
        mlx_mode = entry.get("mlx", {}).get(dtype)
    return (mlx_mode, dtype) if mlx_mode else None


def dtype_name(dtype: str | torch.dtype | None) -> str | None:
    """`"float16"` for `torch.float16` (any `torch.dtype` -> its name); anything else unchanged (validated later)."""
    if dtype is None or isinstance(dtype, str) or "torch" not in sys.modules:  # no torch: not a torch dtype
        return cast("str | None", dtype)
    return str(dtype).removeprefix("torch.") if isinstance(dtype, torch.dtype) else cast("str", dtype)


def _check_args(mode: str, dtype: str | torch.dtype | None) -> tuple[bool, Dtype | None]:
    """Validate `mode` and `dtype` (a string or the torch dtype); returns `(fp32, reduced dtype asked for)`."""
    if mode not in get_args(ModeArg):
        msg = f"mode must be 'portable', 'kernels' or 'auto', got {mode!r}"
        raise OptionsError(msg)
    name = dtype_name(dtype)
    if name not in {None, "float32", "float16", "bfloat16"}:
        msg = f"dtype must be 'float32', 'float16', 'bfloat16' (or the torch dtype) or None, got {dtype!r}"
        raise OptionsError(msg)
    fp32 = name == "float32"
    return fp32, None if fp32 else cast("Dtype", name)


def _no_auto_kernels(  # noqa: PLR0911 - one return per reason
    card: ModelCard, variant: Variant, dev: torch.device, *, fp32: bool, want: Dtype | None
) -> str | None:
    """Why `mode='auto'` skips kernels for `variant` on `dev`, or None to try it."""
    kernels_dtype = card.kernels_dtype_on(dev)
    if "kernels" not in card.modes:
        return "no kernels backend"
    if reason := planned_reason(variant, "kernels"):
        return f"kernels not available yet ({reason})"
    if fp32 and kernels_dtype != "float32":
        return "dtype='float32'"
    if dev.type not in {"cuda", "mps"}:
        return (
            "kernels need a GPU"  # the CUDA libraries are not loadable on the CPU (a family without MPS: Mac default)
        )
    if dev.type == "mps" and not card.mps_kernel_libs:
        return "no Metal kernels for Apple MPS"
    if dev.type == "mps":
        requested = "float32" if fp32 else want or ""
        portable = not requested or requested in card.portable_mps_dtypes
        if portable and requested not in _apple_mlx().get(variant.ref, {}).get("mps_auto", ()):
            return "no measured Metal speedup over portable on Apple MPS"
    if want not in {None, kernels_dtype}:
        return f"kernels computes in {kernels_dtype}, not {want}"
    if dev.type != "mps" and variant.id in _auto_portable():  # measured on CUDA
        return "kernels are not faster than portable on the measured inputs"
    return None


def _auto_mps_dtype(card: ModelCard, variant: Variant) -> Dtype | None:
    """The reduced dtype `mode="auto"` takes for portable on Apple MPS without a `dtype`; None: float32.

    float16 where the card validates it on MPS and the survey measured it faster, or as fast with less memory, than
    float32 (`mps_dtype` of apple_mlx.json): the precision `auto` already takes with the Metal kernels and on CUDA.
    """
    dtype = _apple_mlx().get(variant.ref, {}).get("mps_dtype")
    return dtype if dtype in card.portable_mps_dtypes else None


def load_model(  # noqa: PLR0913 - the arguments of every task's `load`
    task: str,
    model: str,
    cls: type[M],
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    options: Mapping[str, Any] | None = None,
    weights: str | os.PathLike[str] | None = None,
) -> M:
    """Load `model` of `task` as a `cls`; see the task's `load` for the arguments and errors."""
    card, variant = registry.resolve(task, model)
    return load_variant(
        task, card, variant, cls, mode=mode, device=device, dtype=dtype, options=options, weights=weights
    )


def load_variant(  # noqa: C901, PLR0912, PLR0913, PLR0915 - the arguments of `load_model`
    task: str,
    card: ModelCard,
    variant: Variant,
    cls: type[M],
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    options: Mapping[str, Any] | None = None,
    weights: str | os.PathLike[str] | None = None,
    state: Mapping[str, torch.Tensor] | None = None,
    via_mlx: bool = True,
) -> M:
    """`load_model` of a resolved (possibly derived) `variant`; `state`: the state dict of `weights`, already read.

    `via_mlx=False` keeps a load on Apple MPS on PyTorch (the fallback of an MLX port that `auto` chose).

    A task that reads a user's checkpoint itself (e.g. to detect its architecture and map its keys) passes the
    derived variant (its `params`) and the mapped state dict; the runners get it from `Context.state_dict`.
    """
    log = logging.getLogger(f"fastforks.{task}")
    registry.require_commercial(card, variant)
    registry.require(card, variant.ref)
    require_available(variant, "load")
    fp32, want = _check_args(mode, dtype)  # every argument is checked before `weights` logs its warning
    on_mlx = isinstance(device, str) and device.strip().lower() == MLX  # "MLX" too
    if not on_mlx:
        warmup.prime(device)  # the CUDA context starts next to the torch import of `resolve_device`
    dev = arrays.device("cpu") if on_mlx else resolve_device(device, card)
    warmup.primed(dev)
    opts = check_options(card, {} if options is None else options, variant.ref)
    files = None if weights is None else user_weights(variant, weights, log)
    if state is not None and files is None:
        msg = "state needs the weights file it was read from"
        raise ValueError(msg)
    asked = "float32" if fp32 else want
    if on_mlx:
        return _load_mlx(cls, card, variant, mode=mode, dtype=asked, options=opts, weights=files, state=state, log=log)
    # A family without a validated MPS dtype defaults to the CPU on a Mac; its MLX port is still the Apple default, as
    # for a family of `_MLX_UNTIL_ROUTED` that no survey run routes yet. Results then stay on the CPU.
    cpu_default = (
        device is None
        and mode == "auto"
        and _apple_silicon()
        and bool(card.portable_mlx_dtypes)
        and (dev.type == "cpu" or (dev.type == "mps" and _mlx_until_routed(card, variant)))
    )
    mlx_dev = arrays.device("mps") if cpu_default else dev
    result_dev = resolve_device("cpu") if cpu_default and dev.type == "mps" else dev
    if (
        mlx_dev.type == "mps"
        and via_mlx
        and (
            m := _mps_via_mlx(
                cls,
                card,
                variant,
                mode=mode,
                dtype=asked,
                dev=result_dev,
                opts=opts,
                files=files,
                state=state,
                log=log,
                cpu_default=cpu_default,
            )
        )
        is not None
    ):
        if state is None:  # a caller's state dict is not kept alive for a fallback
            # set by the loader, like `_result_device`
            m.__dict__["_mps_fallback"] = functools.partial(
                load_variant,
                task,
                card,
                variant,
                cls,
                mode=mode,
                device=None if cpu_default else dev,
                dtype=dtype,
                options=options,
                weights=weights,
                via_mlx=False,
            )
        return m
    dev = _torch_device(dev)  # a PyTorch load from here on
    if fp32 and mode == "kernels" and card.kernels_dtype_on(dev) != "float32":
        msg = "kernels runs reduced-precision kernels here; use mode='portable' with dtype='float32'"
        raise OptionsError(msg)
    auto = mode == "auto"
    if auto:
        reason = _no_auto_kernels(card, variant, dev, fp32=fp32, want=want)
        if reason is None:
            try:
                m = _build(
                    cls, card, variant, mode="kernels", device=dev, options=opts, want=want, weights=files, state=state
                )
            except BackendUnavailableError as e:
                reason = f"kernels unavailable ({e})"
            else:
                log.info("%s: using kernels", variant.ref)
                return m
        # a kernels that failed on a GPU it supports is a WARNING; by design (fp32, no kernels, other dtype, CPU) INFO
        failed = reason.startswith("kernels unavailable") and dev.type in {"cuda", "mps"}
        level = logging.WARNING if failed else logging.INFO
        log.log(level, "%s: %s; using portable", variant.ref, reason)
        mode = "portable"
        if dev.type == "mps" and want is None and not fp32 and (want := _auto_mps_dtype(card, variant)):
            log.info("%s: computing in %s on Apple MPS (validated, measured faster or leaner)", variant.ref, want)
    if mode == "kernels" and "kernels" in card.modes:
        require_available(variant, "kernels")
    if mode not in card.modes:
        msg = f"{variant.ref} has no {mode!r} backend (has: {', '.join(card.modes)})"
        if mode == "kernels" and card.no_kernels_reason:
            msg += f": {card.no_kernels_reason}"
        if mode == "kernels" and dev.type == "mps":
            msg += f"; use {_mps_alternatives(card)}"
        raise BackendUnavailableError(msg)
    try:
        return _build(
            cls, card, variant, mode=mode, device=dev, options=opts, fp32=fp32, want=want, weights=files, state=state
        )
    except OptionsError as e:
        if not (auto and want is not None and "cannot compute in" in str(e)):
            raise
        have = card.kernels_dtype_on(dev) if "kernels" in card.modes else "none"
        msg = f"{e} (mode='auto' found no backend for {want} on {dev.type}: the kernels backend computes in {have})"
        raise OptionsError(msg) from e


def _mps_via_mlx(  # noqa: PLR0913 - the resolved arguments of `load_model`
    cls: type[M],
    card: ModelCard,
    variant: Variant,
    *,
    mode: ModeArg,
    dtype: Dtype | None,
    dev: torch.device,
    opts: Mapping[str, Any],
    files: tuple[Path, ...] | None,
    state: Mapping[str, torch.Tensor] | None,
    log: logging.Logger,
    cpu_default: bool = False,
) -> M | None:
    """The MLX port `mode="auto"` takes for `device="mps"` (`_mlx_for_mps`), results on `dev`; None: PyTorch.

    `backend` stays what the port runs: device `"mlx"`, its own mode (`portable`, or `kernels` with their names).
    """
    if (route := _mlx_for_mps(card, variant, mode, dtype, cpu_default=cpu_default)) is None:
        has_mlx = card.portable_mlx_dtypes and importlib.util.find_spec("mlx") is not None
        if mode == "auto" and has_mlx and os.environ.get("FASTFORKS_MLX", "1") != "0":
            log.info('%s: an MLX port exists; load(..., device="mlx") runs it (slower first call)', variant.ref)
        return None
    try:
        m = _load_mlx(
            cls, card, variant, mode=route[0], dtype=route[1], options=opts, weights=files, state=state, log=log
        )
    except (MissingDependencyError, KernelUnavailableError) as e:
        log.warning("%s: the MLX port is unavailable (%s); using PyTorch MPS", variant.ref, e)
        return None
    log.info(
        "%s: Apple silicon default: the MLX port in %s (%s, torch-free where the port allows); "
        'device="mps" with FASTFORKS_MLX=0 or an explicit mode="portable"/"kernels" runs PyTorch MPS instead',
        variant.ref,
        route[1],
        route[0],
    )
    m._result_device = m.device = dev  # noqa: SLF001 - set by the loader, like the backend; inputs stay on the CPU
    return m


def _surveyed_mlx(card: ModelCard, ref: str) -> tuple[Mode, Dtype] | None:
    """The fastest passing MLX run of the Mac survey (`mlx_default` of apple_mlx.json), if the card still offers it."""
    best = _apple_mlx().get(ref, {}).get("mlx_default")
    if best and (best[0] == "portable" or card.mlx_kernel_libs) and best[1] in card.mlx_dtypes(best[0]):
        return best[0], best[1]
    return None


def mlx_default(card: ModelCard, ref: str) -> tuple[Mode, Dtype]:
    """What `load(ref, device="mlx")` runs without `mode` and `dtype` (for a card with an MLX port)."""
    best = _surveyed_mlx(card, ref)
    if best:
        return best
    mode: Mode = "kernels" if card.mlx_kernel_libs else "portable"
    return mode, card.mlx_dtypes(mode)[0]


def _load_mlx(  # noqa: PLR0913 - the resolved arguments of `load_model`
    cls: type[M],
    card: ModelCard,
    variant: Variant,
    *,
    mode: ModeArg,
    dtype: Dtype | None,
    options: Mapping[str, Any],
    weights: tuple[Path, ...] | None,
    state: Mapping[str, torch.Tensor] | None,
    log: logging.Logger,
) -> M:
    """`load_model` on the Apple MLX backend (`device="mlx"`): the family's MLX port, as its card declares it.

    `mode` and `dtype` mean what they mean elsewhere; the dtypes are the card's `mlx_dtypes` of the mode. Without a
    `dtype`, the fastest passing (mode, dtype) of the Mac survey (`mlx_default` of apple_mlx.json) is taken where it
    fits `mode`; otherwise the card's first dtype (float32). `auto` uses kernels if the port has them at the dtype, and
    says so in the log.

    Raises:
        BackendUnavailableError: The family has no MLX port, or none of `mode`.
        MissingDependencyError: The `mlx` package is not installed (it exists for Apple silicon only).
        OptionsError: The port does not run in `dtype`.
    """
    forked.check_mlx(variant.ref)
    if not card.portable_mlx_dtypes:
        msg = f"{variant.ref} has no Apple MLX port (device='mlx'); use device='mps' or 'cpu'"
        raise BackendUnavailableError(msg)

    def build(mode: Mode, chosen: Dtype | None = None) -> M:
        have = card.mlx_dtypes(mode)
        if dtype is not None and dtype not in have:
            msg = f"{card.family} {mode} on mlx cannot compute in {dtype}; dtype must be one of {list(have)}"
            raise OptionsError(msg)
        return _build_mlx(
            cls,
            card,
            variant,
            mode=mode,
            dtype=chosen or dtype or have[0],
            options=options,
            weights=weights,
            state=state,
        )

    best = _surveyed_mlx(card, variant.ref)
    if (
        dtype is None and best and mode in {"auto", best[0]}
    ):  # the fastest passing MLX run of the survey (goldens checked)
        log.info("%s: using %s %s on mlx (fastest measured)", variant.ref, best[0], best[1])
        return build(best[0], best[1])
    if mode == "auto":  # MLX kernels are Metal sources MLX compiles itself: declared means available
        if card.mlx_kernel_libs and (dtype is None or dtype in card.kernels_mlx_dtypes):
            mode = "kernels"
            log.info("%s: using kernels on mlx", variant.ref)
        else:
            reason = f"MLX kernels do not compute in {dtype}" if card.mlx_kernel_libs else "no MLX kernels"
            log.info("%s: %s; using portable on mlx", variant.ref, reason)
            mode = "portable"
    if mode == "kernels" and not card.mlx_kernel_libs:
        msg = f"{variant.ref} (mode='kernels'): the MLX port has no kernels; use mode='portable'"
        raise BackendUnavailableError(msg)
    return build(mode)


def _build_mlx(  # noqa: PLR0913 - the resolved arguments of `_load_mlx`
    cls: type[M],
    card: ModelCard,
    variant: Variant,
    *,
    mode: Mode,
    dtype: Dtype,
    options: Mapping[str, Any],
    weights: tuple[Path, ...] | None,
    state: Mapping[str, torch.Tensor] | None,
) -> M:
    """Build the family's `RUNNERS["<mode>_mlx"]`; its host device (image preparation, results) is the CPU."""
    runtime = importlib.import_module("fastforks._core.mlx")  # MissingDependencyError without the mlx extra
    runtime.setup()
    runtime.warm_device()
    try:
        tags = tuple(importlib.import_module(f"fastforks.kernels.{n}").load().tag for n in card.mlx_kernel_libs)
    except KernelUnavailableError as e:
        raise KernelUnavailableError(e.library, e.reason, model=variant.ref) from e
    tags = tags if mode == "kernels" else ()
    rcls = registry.import_mlx(card).RUNNERS[f"{mode}_mlx"]
    if runtime.graph_switch():  # diagnostics: the exported-graph runner the hand-written network replaced
        rcls = getattr(registry.import_model(card), "GRAPH_RUNNERS", {}).get(f"{mode}_mlx", rcls)

    def construct(rcls: type[Runner]) -> Runner:
        array_runner = getattr(rcls, "arrays", "torch") == "numpy"
        device = cast("torch.device", arrays.HOST) if array_runner else torch.device("cpu")
        ctx = Context(
            card, variant, mode, device, dtype, make_params(rcls.Params, card, variant, options), tags, weights, state
        )
        if array_runner:  # hand-written on NumPy arrays: no exported graphs, so no plan cache (and no torch)
            with runtime.shared_streams():
                return _construct(rcls, ctx)
        from fastforks.shared import mlx_plan_cache  # noqa: PLC0415 - MLX loads only

        # the runner's MLX modules get on-disk plan cache keys of this load (FASTFORKS_MLX_PLAN_CACHE; off by default)
        with mlx_plan_cache.scope(repr((variant.ref, mode, dtype, ctx.params, weights))), runtime.shared_streams():
            return _construct(rcls, ctx)

    try:
        runner = construct(rcls)
    except RunnerFallback:  # the torch-free runner does not cover this load: the family's PyTorch-glue port
        runner = construct(registry.import_model(card).MLX_FALLBACK[f"{mode}_mlx"])
    if dtype != "float32" and os.environ.get(runtime.AUDIT_ENV) == "1":
        runtime.dtype_audit(runner, f"{variant.ref} {mode} {dtype}")
    backend = Backend(
        mode,
        MLX,
        dtype,
        tags,
        _checkpoint_id(weights),
        library=_library_version(),
        weights=() if weights else tuple(f.sha256 for f in variant.weights),
    )
    arrays.preload_torch()  # the torch results import torch in the first call otherwise (0.4-0.8 s)
    return cls(runner, backend, options)


def user_weights(variant: Variant, path: str | os.PathLike[str], log: logging.Logger | None = None) -> tuple[Path, ...]:
    """The files of `load(weights=path)` for `variant`, one per weight file of the variant, in its order.

    A variant with one weight file takes that file, or a directory holding it under its recorded name; one with
    several takes a directory holding each as `<dir>/<name>` (names may have sub-directories, e.g. a diffusers
    layout). Weights that ship inside an archive are given as the extracted file. Nothing is hash-checked.

    Args:
        variant: The variant to load.
        path: The user's file or directory.
        log: Gets one WARNING that the files are unverified (none for the pinned files, verified unchanged).

    Raises:
        WeightsError: `path` does not exist, or does not hold the files the variant needs.
    """
    p = Path(os.fspath(path)).expanduser()
    names = [s.name for s in variant.weights]
    if not p.exists():
        msg = f"weights={str(path)!r}: no such file or directory"
        raise WeightsError(msg)
    if p.is_file():
        if len(names) == 1:
            return _unverified((p,), variant, log)
        msg = (
            f"weights={str(path)!r} is a file, but {variant.ref} has {len(names)} weight files; pass a directory"
            f" holding them as {', '.join(f'<dir>/{n}' for n in names)}"
        )
        raise WeightsError(msg)
    files = tuple(p / n for n in names)
    missing = [n for n, f in zip(names, files, strict=True) if not f.is_file()]
    if missing:
        hint = " (or pass the file itself)" if len(names) == 1 else ""
        msg = f"weights={str(path)!r}: {variant.ref} needs {', '.join(missing)} in this directory{hint}"
        raise WeightsError(msg)
    return _unverified(files, variant, log)


def _unverified(paths: tuple[Path, ...], variant: Variant, log: logging.Logger | None) -> tuple[Path, ...]:
    # the pinned files themselves (verified unchanged, e.g. a composite passing its encoder's checked file) are quiet
    if log is not None and not all(stamped(p, s) for p, s in zip(paths, variant.weights, strict=True)):
        log.warning(
            "%s: unverified weights from %s (not hash-checked; the golden parity of %s does not apply)",
            variant.ref,
            ", ".join(map(str, paths)),
            variant.ref,
        )
    return paths


def resolve_device(device: str | torch.device | None, card: ModelCard | None = None) -> torch.device:
    """The device for `load`, with an index for CUDA; an unknown or unusable device is an `OptionsError`.

    The default is CUDA if available, else Apple MPS for a family validated on it (`card.portable_mps_dtypes`),
    else the CPU.

    On Apple silicon without torch imported, the default and `"mps"` / `"cpu"` resolve without importing it (no CUDA
    there; MPS availability is checked when a PyTorch load needs it, `_torch_device`): the MLX route decides first.
    """
    if "torch" not in sys.modules and _apple_silicon() and (device is None or device in {"mps", "cpu"}):
        on_mps = device == "mps" or (device is None and card is not None and bool(card.portable_mps_dtypes))
        return cast("torch.device", arrays.Device("mps" if on_mps else "cpu"))
    if device is None:
        if torch.cuda.is_available():
            _amd_channels_last()
            return default_gpu()
        _explain_cpu()
        on_mps = card is not None and bool(card.portable_mps_dtypes) and torch.backends.mps.is_available()
        return torch.device("mps" if on_mps else "cpu")
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as e:
        examples = "'cpu', 'cuda', 'cuda:1', 'mps'" + (", 'mlx'" if card is not None else "")
        msg = f"invalid device {device!r} (e.g. {examples}): {e}"
        raise OptionsError(msg) from e
    if dev.type == "cuda":
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if count == 0:
            msg = (
                f"device {device!r}: torch {torch.__version__} has no usable CUDA GPU"
                " (install a CUDA build of PyTorch, or use device='cpu')"
            )
            raise OptionsError(msg)
        if dev.index is not None and dev.index >= count:
            msg = f"device {device!r}: this machine has {count} CUDA device(s)"
            raise OptionsError(msg)
        _amd_channels_last()
    if dev.type == "mps" and not torch.backends.mps.is_available():
        msg = f"device {device!r}: MPS is not available in this torch build / on this machine"
        raise OptionsError(msg)
    return cuda_device(dev)


def _amd_channels_last() -> None:
    """Let PyTorch's convolutions on AMD GPUs keep channels-last tensors in that layout.

    By default they convert every channels-last input to NCHW and return NCHW. The models run channels-last: without
    the conversions regnety_160 takes 3.9 instead of 7.0 ms and film 258 instead of 355 ms (RX 7900 XTX). PyTorch reads
    the variable at every convolution; a value the user has set stays.
    """
    if torch.version.hip:
        os.environ.setdefault("PYTORCH_MIOPEN_SUGGEST_NHWC", "1")


_AMD_CALLS: dict[int | None, tuple[float, float]] = {}  # GPU: when the last call ended, when the last burst was sent


def _amd_burst_due(index: int | None, now: float) -> bool:
    """Whether a call that ends `now` sends a burst: every 0.5 s, while calls follow each other within 2 s."""
    called, sent = _AMD_CALLS.get(index, (-math.inf, -math.inf))
    due = now - called < 2 and now - sent >= 0.5  # noqa: PLR2004
    _AMD_CALLS[index] = (now, now if due else sent)
    return due


def _keep_amd_speed(device: torch.device) -> None:
    """Keep an AMD GPU at its high speed while models run on it: now and then a burst of writes to its memory.

    A model that writes little gets slower 1 to 3 s after it was loaded, probably as the driver lowers the memory clock:
    efficientnet_v2_s 2.95 -> 3.67 ms, portable 4.55 -> 5.12, vit_base 1.77 -> 2.04 (RX 7900 XTX, WSL2). 640 MB of
    writes in a row, 1.4 ms, every 0.5 s prevent that; the same amount spread over the calls, or reads, do not.
    """
    if not _amd_burst_due(device.index, time.monotonic()) or torch.cuda.is_current_stream_capturing():
        return
    block = torch.ones(1 << 20, dtype=torch.float32, device=device)
    for _ in range(160):
        block.mul_(1.0)


@functools.cache
def _explain_cpu() -> None:
    """One warning if there is an NVIDIA GPU that this PyTorch cannot use (Windows: `pip install torch` has no CUDA)."""
    if "CUDA_VISIBLE_DEVICES" not in os.environ and (cuda := driver_with_gpu()) is not None:
        logging.getLogger("fastforks").warning(
            "models run on the CPU: torch %s cannot use this machine's NVIDIA GPU (its driver supports up to CUDA "
            "%d.%d); %s, or pass device='cpu'",
            torch.__version__,
            *cuda,
            torch_remedy(cuda),
        )


@functools.cache
def _apple_silicon() -> bool:
    """MacOS on Apple silicon: no CUDA, MPS with every supported torch build."""
    import platform  # noqa: PLC0415 - only here

    return sys.platform == "darwin" and platform.machine() == "arm64"


def _torch_device(dev: torch.device) -> torch.device:
    """`dev` as a `torch.device` (imports torch): a `Device` that `resolve_device` gave without torch, checked."""
    if isinstance(dev, arrays.Device):
        importlib.import_module("torch")
        return resolve_device(str(dev))
    return dev


def claim_kernels_device(device: torch.device, *, check: bool = False) -> None:
    """Kernel handles and buffers of `kernels` are process-wide: allow one CUDA device per process.

    `check`: only raise if another device has them (before a build, which may still fail).
    """
    with _KERNELS_DEVICE_LOCK:
        if not _KERNELS_DEVICE:
            _KERNELS_DEVICE.extend([] if check else [device])
        elif _KERNELS_DEVICE[0] != device:
            msg = (
                f"kernels already runs on {_KERNELS_DEVICE[0]} in this process; use one process per GPU (got {device})"
            )
            raise BackendUnavailableError(msg)


def _canonical_names(card: ModelCard, options: Mapping[str, Any], model: str | None) -> dict[str, Any]:
    """`options` under their card names (aliases mapped)."""
    renamed = {card.option_aliases.get(k, k): v for k, v in options.items()}
    if len(renamed) < len(options):
        both = sorted(k for k in options if k in card.option_aliases and card.option_aliases[k] in options)
        msg = f"option(s) {both} given twice: each is an alias of another given option ({model or card.family})"
        raise OptionsError(msg)
    return renamed


def check_options(card: ModelCard, options: Mapping[str, Any], model: str | None = None) -> dict[str, Any]:
    """The options that differ from the card defaults; raises on unknown keys, wrong types and bad values."""
    if not isinstance(options, Mapping):
        msg = f"options must be a dict such as {{'iters': 8}}, got {type(options).__name__}"
        raise OptionsError(msg)
    if "fp32_accumulate" in options:  # an option until 0.5.0
        msg = "fp32_accumulate has no effect (an error after 2027-01-20); more exact: mode='portable', dtype='float32'"
        warnings.warn(msg, FutureWarning, stacklevel=6)  # the caller of `<task>.load`
        options = {k: v for k, v in options.items() if k != "fp32_accumulate"}
    unknown = set(options) - set(card.options) - set(card.option_aliases)
    if unknown:
        hints = []
        for k in sorted(unknown, key=str):
            close = difflib.get_close_matches(str(k), [*card.options, *card.option_aliases], n=1)
            hints.append(f"{k!r} (did you mean {card.option_aliases.get(close[0], close[0])!r}?)" if close else repr(k))
        msg = (
            f"unknown option(s) {', '.join(hints)} for {model or card.family}; "
            f"valid options: {', '.join(card.options) or 'none'} (defaults {dict(card.options)})"
        )
        raise UnknownOptionError(msg)
    options = _canonical_names(card, options, model)
    for k, v in options.items():
        default = card.options[k]
        int_for_float = isinstance(default, float) and type(v) is int  # exact type: not a module (no bool)
        if type(v) is not type(default) and not int_for_float:  # exact type: not a module
            msg = f"option {k!r} must be {type(default).__name__}, got {type(v).__name__}"
            raise OptionsError(msg)
        if isinstance(v, float) and not math.isfinite(v):  # NaN passes every `<` check
            msg = f"option {k!r} must be finite, got {v}"
            raise OptionsError(msg)
        if k in card.option_choices and v not in card.option_choices[k]:
            msg = f"option {k!r} must be {card.option_bounds(k)}, got {v!r}"
            raise OptionsError(msg)
        if (k in card.option_min and v < card.option_min[k]) or (k in card.option_max and v > card.option_max[k]):
            msg = f"option {k!r} must be {card.option_bounds(k)}, got {v}"
            raise OptionsError(msg)
    return {k: v for k, v in options.items() if v != card.options[k]}


def make_params(cls: type[Any], card: ModelCard, variant: Variant, options: Mapping[str, Any]) -> object:
    """The runner's `Params` from the card `[params]`, the variant's params, the option defaults and `options`."""
    values = {**card.params, **variant.params, **card.options, **options}
    names = {f.name for f in dataclasses.fields(cls)}
    if set(values) != names:
        msg = f"{card.family}: card params / options {sorted(values)} do not match {cls.__qualname__} {sorted(names)}"
        raise CardError(msg)
    return cls(**values)


def compute_dtype(  # noqa: PLR0913 - the resolved arguments of `_build`
    card: ModelCard,
    runner: type[Runner],
    mode: Mode,
    device: torch.device,
    *,
    fp32: bool = False,
    want: Dtype | None = None,
) -> Dtype:
    """Main compute dtype: the card's for kernels; for portable the card's validated CUDA dtype, else float32.

    `want` (`load(dtype=)`, never float32: that is `fp32`) must be what the backend implements.

    Raises:
        OptionsError: `want` is not available for this mode and device.
    """
    if want is not None:
        if mode == "kernels":
            if want != card.kernels_dtype_on(device):
                msg = f"{card.family} kernels computes in {card.kernels_dtype_on(device)}, not {want}"
                raise OptionsError(msg)
            return want
        have = {"cuda": runner.dtypes, "mps": card.portable_mps_dtypes}.get(device.type, ())
        if want not in have:
            where = f"portable on {device.type}" if device.type != "cuda" else "portable"
            msg = f"{card.family} {where} cannot compute in {want}; dtype must be one of {list(have) or ['float32']}"
            raise OptionsError(msg)
        if device.type == "cuda" and want != card.portable_cuda_dtype:
            logging.getLogger("fastforks").warning(
                "%s: portable %s is not the validated dtype (%s)", card.family, want, card.portable_cuda_dtype
            )
        if device.type == "cuda" and want == "bfloat16" and torch.cuda.get_device_capability(device)[0] < _AMPERE:
            logging.getLogger("fastforks").warning(
                "%s: %s has no bfloat16 hardware; torch emulates it, slowly (float16 or float32 run at full speed)",
                card.family,
                torch.cuda.get_device_name(device),
            )
        return want
    if mode == "kernels":
        return card.kernels_dtype_on(device)
    if device.type != "cuda" or fp32:
        return "float32"
    return _validated_cuda_dtype(card, runner, device)


def _validated_cuda_dtype(card: ModelCard, runner: type[Runner], device: torch.device) -> Dtype:
    """The card's portable CUDA dtype; float32 instead of bfloat16 on GPUs older than Ampere (no bf16 hardware)."""
    if card.portable_cuda_dtype not in runner.dtypes:
        msg = f"{card.family}: portable cuda_dtype {card.portable_cuda_dtype!r} not implemented ({list(runner.dtypes)})"
        raise CardError(msg)
    if card.portable_cuda_dtype == "bfloat16" and torch.cuda.get_device_capability(device)[0] < _AMPERE:
        # torch only emulates bf16 there, slowly; float16 overflows for these models
        logging.getLogger("fastforks").info(
            "%s: %s has no bfloat16 hardware; computing in float32", card.family, torch.cuda.get_device_name(device)
        )
        return "float32"
    return card.portable_cuda_dtype


def _no_autocast(device: torch.device) -> contextlib.AbstractContextManager:
    """Turn off the caller's autocast on the CPU and on `device` (if on), a no-op context when none is on (usual).

    The results and their reported precision are those without it; runners that use autocast enter their own.
    """
    on = [t for t in dict.fromkeys(("cpu", device.type)) if torch.is_autocast_enabled(t)]
    if not on:
        return contextlib.nullcontext()
    stack = contextlib.ExitStack()
    for t in on:
        stack.enter_context(torch.autocast(t, enabled=False))
    return stack


def runner_class(card: ModelCard, mode: Mode, device: torch.device | None = None) -> type[Runner]:
    """The family's runner for `mode` on `device` (imports the model code); kernels on MPS: `RUNNERS["kernels_mps"]`."""
    key = "kernels_mps" if mode == "kernels" and device is not None and device.type == "mps" else mode
    return registry.import_model(card).RUNNERS[key]


def _mismatch(e: Exception, files: tuple[Path, ...], ref: str) -> CheckpointMismatchError | None:
    """`e` as a `CheckpointMismatchError` naming the user's `files` if it says their state dict does not fit `ref`.

    Only `load_strict`'s and a strict `Module.load_state_dict`'s errors qualify; files that cannot be read already
    raise a `WeightsError` naming them (`Context.state_dict`), and any other error (CUDA, a kernel) is not
    about the weights.
    """
    what = f"weights={', '.join(map(str, files))} for {ref}"
    if isinstance(e, KeyError):  # a family that reads a tensor by name from the user's file
        return CheckpointMismatchError(what, f"the checkpoint has no {e.args[0] if e.args else '?'!r}")
    if isinstance(e, CheckpointMismatchError):
        return CheckpointMismatchError(what, e.details)
    if (keys := torch_mismatch(e)) is not None:
        return CheckpointMismatchError(what, mismatch_details(*keys))
    return None


def _mps_alternatives(card: ModelCard) -> str:
    """What to load instead of `mode="kernels"` on Apple MPS where the family has no Metal kernels."""
    mlx = " or device='mlx' (its Apple MLX port)" if card.portable_mlx_dtypes else ""
    return f"mode='auto' or 'portable'{mlx}"


def _kernel_tags(card: ModelCard, variant: Variant, device: torch.device) -> tuple[str, ...]:
    """Load the kernel libraries of the kernels backend on `device`; their tags."""
    libs = card.kernel_libs_on(device)
    if not libs:  # a family with CUDA kernels only, on MPS
        msg = f"{variant.ref} (mode='kernels'): no Metal kernels for Apple MPS; use {_mps_alternatives(card)}"
        raise BackendUnavailableError(msg)
    try:
        return tuple(importlib.import_module(f"fastforks.kernels.{n}").load(device).tag for n in libs)
    except KernelUnavailableError as e:
        raise KernelUnavailableError(e.library, e.reason, model=variant.ref) from e


def adapt_to_device(runner: Runner, mode: Mode, device: torch.device) -> None:
    """Device-specific changes after a build: on Apple MPS, `mps.adapt` on every `runner.networks()` (portable)."""
    if device.type == "mps":
        mps.sync_at_exit()
        if mode == "portable":
            for net in runner.networks():
                mps.adapt(net)


def _build(  # noqa: PLR0913 - the resolved arguments of `load_model`
    cls: type[M],
    card: ModelCard,
    variant: Variant,
    *,
    mode: Mode,
    device: torch.device,
    options: Mapping[str, Any],
    fp32: bool = False,
    want: Dtype | None = None,
    weights: tuple[Path, ...] | None = None,
    state: Mapping[str, torch.Tensor] | None = None,
) -> M:
    if mode == "kernels" and device.type == "cuda":
        claim_kernels_device(device, check=True)
    if device.type == "cuda":
        warmup.start(device)  # CUDA library start-up overlaps with the build below
    # Kernel libraries are checked before any weights are fetched, so `kernels` fails fast.
    tags = _kernel_tags(card, variant, device) if mode == "kernels" else ()
    rcls = runner_class(card, mode, device)
    dtype = compute_dtype(card, rcls, mode, device, fp32=fp32, want=want)
    params = make_params(rcls.Params, card, variant, options)
    ctx = Context(card, variant, mode, device, dtype, params, tags, weights, state)
    groups = []
    if device.type == "cuda":
        with contextlib.suppress(WeightsError):  # not on this machine yet: the build downloads them
            read_cold(ctx.weights(allow_download=False))
        runner, groups = _construct_cuda(rcls, ctx)
    else:
        runner = _construct(rcls, ctx)
    if mode == "kernels" and device.type == "cuda":
        claim_kernels_device(device)
        if "fvm_conv" in card.kernel_libs_on(device):
            importlib.import_module("fastforks._optimize.conv_ops").fuse_linears(runner, every=runner.replays)
            if runner.replays:
                importlib.import_module("fastforks.kernels.cudnn_hacc").route_patches(runner)
    adapt_to_device(runner, mode, device)
    if device.type == "cuda":
        warmup.wait(device)  # the loaded model starts on a clean device: no warm-up step (cuBLAS workspace) still live
        torch.cuda.empty_cache()  # nor the build's freed buffers (device checkpoint copies, casts) as reserved memory
    backend = Backend(
        mode,
        str(device),
        dtype,
        (*tags, *runner.extra_kernel_tags),
        _checkpoint_id(weights),
        library=_library_version(),
        weights=() if weights else tuple(f.sha256 for f in variant.weights),
    )
    model = cls(runner, backend, options)
    model._streamed_blocks = groups
    if mode == "kernels" and device.type == "cuda":
        model._torch_ops = ops_of(card.kernel_libs_on(device), every=runner.replays)
    _settle(device)
    return model


def _construct(rcls: type[Runner], ctx: Context) -> Runner:
    """`rcls(ctx)`; an error that says the user's `weights=` files do not fit becomes a `CheckpointMismatchError`."""
    try:
        if getattr(rcls, "arrays", "torch") == "numpy":  # builds no torch modules (and must not import torch)
            return rcls(ctx)
        # the checkpoint overwrites the initial values: skip the random fill; the build runs at the requested dtype
        # whatever the caller's `torch.set_default_dtype`
        with deferred_init(), torch_defaults():
            return rcls(ctx)
    except (RuntimeError, KeyError) as e:  # CheckpointMismatchError is a WeightsError, a RuntimeError
        _raise_jetson_full(e)
        error = None if ctx.user_weights is None else _mismatch(e, ctx.user_weights, ctx.variant.ref)
        if error is None:
            raise
        raise error from e
    finally:
        ctx.drop_state()


def _construct_cuda(rcls: type[Runner], ctx: Context) -> tuple[Runner, list[HostBlocks]]:
    """`_construct` and the blocks it streams from the host; once more if the system's file cache was in the way."""
    from fastforks.shared.host_blocks import collect_blocks  # noqa: PLC0415 - torch CUDA runners only

    state = ctx.user_state  # `_construct` drops it
    runner, groups = None, []
    try:
        with collect_blocks() as groups:
            runner = _construct(rcls, ctx)
    except RuntimeError as e:
        if not (_gpu_full(e) and hidden_room(ctx.device)):
            raise
    files = () if state is not None or not hidden_room(ctx.device) else ctx.weights()
    if runner is None:  # after the `except` block: its traceback holds the tensors of the failed build
        make_room(ctx.device)
        ctx = dataclasses.replace(ctx, user_state=state)
        with files_make_way(files), collect_blocks() as groups:
            runner = _construct(rcls, ctx)
    drop_files(files)
    return runner, groups


def _library_version() -> str:
    from fastforks import __version__  # noqa: PLC0415 - the package imports this module

    return __version__


def _checkpoint_id(files: tuple[Path, ...] | None) -> tuple[str, ...]:
    """`Backend.checkpoint` of the user's weight files (a stat each: no hashing of multi-GB files)."""
    out = []
    for f in files or ():
        st = f.stat()
        out.append(f"{f.resolve()}:{st.st_size}:{st.st_mtime_ns}")
    return tuple(out)


def _settle(device: torch.device) -> None:
    """The device-side end of a build: the build's cached blocks freed."""
    if device.type == "cuda":
        # The build's transient blocks (fp32 BN-fold probes that pick large cuDNN workspaces, checkpoint copies before
        # the cast) would stay cached and count in the reserved memory for good (regnety_160 3990 -> 250 MiB).
        torch.cuda.empty_cache()
