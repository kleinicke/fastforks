"""Calls of a patched model on CUDA: run as the calls of a `load` model, and from a CUDA graph where one pays off.

The CUDA graphs of registry models are tested one by one, but a user's network is unknown. A graph repeats the kernels
of one call at the addresses of that call and runs none of the network's Python code. `Calls` therefore

- captures an input shape only after a call that left the modules as they were (no counters, memories or caches that
  a call fills) and only without module hooks;
- keeps every tensor alive that the captured call read;
- compares the first replay with the network on another image;
- drops the graphs once a weight, a buffer or an attribute of a module is no longer the captured one (values written
  into a captured weight are read by the next replay).

Whatever fails one of these runs eagerly; a network without graphs says why in `FastModel.report["cuda_graphs"]`.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import importlib
import inspect
import itertools
import logging
import math
import operator
import threading
from collections import OrderedDict, deque
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn.modules import module as torch_module
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.hooks import RemovableHandle

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.kernels import checked
from fastforks._core.model import _GPU_CALLS, Backend, Model, _no_autocast, _note_shapes
from fastforks._core.runner import Runner
from fastforks._core.torch_ops import ops_of
from fastforks._core.upload import retain_for_cuda_graph
from fastforks.shared.cuda_graphs import GraphCache, graph_replay_allowed, graph_request

from . import mapped, to_float
from .fold import hooked

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from . import FastModel

log = logging.getLogger("fastforks")

FAR = 0.1  # outputs further apart than this share of the largest value are not rounding: overflow, or a wrong graph
_ROUNDING, _MARGIN = 0.01, 4  # an unknown network on kernels: as far off as this, or as this many times autocast
_NO_IMAGE = "no test image gives outputs to compare"
_STAND_INS = "cudnn_hacc", "torch_ln", "flash_hacc", "torch_resize"  # as in the cards; `optimize` loads the others
_GRAPH_NUMEL = 16 * 3 * 224 * 224  # fixed: largest image batch with a graph where no timing decides (Windows)
_SHAPES = 256  # fixed: input shapes remembered
_LOOKS = 8  # fixed: calls in a row that may change the modules (first calls fill caches)
_SIDES = 224, 256, 299, 384, 64, 32  # test image sizes for networks that do not tell theirs
_ENTRIES = 200_000  # fixed: objects followed in one network
_OPAQUE = {"torch", "logging", "threading", "weakref", "functools"}  # packages whose objects are not looked into
_OWN = tuple(vars(nn.Module()))  # the attributes that `nn.Module.__init__` sets, before the module's own
_READ = operator.itemgetter("training", "_parameters", "_buffers", "_modules")
_END = object()
_UNREAD = {k for k in vars(nn.Module()) if "hook" in k}


def _fresh(y: torch.Tensor) -> torch.Tensor:
    """`to_float` as a new tensor: the next replay overwrites the graph's own."""
    return y.float() if y.is_floating_point() and y.dtype != torch.float32 else y.clone()


def _plain(v: object) -> object:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    msg = f"an output of type {type(v).__name__} may hold tensors"
    raise TypeError(msg)


def difference(got: object, want: object) -> float:
    """The largest error of the outputs `got`, as a share of the largest value of `want` (integers: how many differ)."""
    worst = 0.0
    for a, b in zip(tree_leaves(got), tree_leaves(want), strict=True):
        if not isinstance(b, torch.Tensor) or not b.numel():
            continue
        if not b.is_floating_point():
            worst = max(worst, float((a != b).float().mean()))
            continue
        a, b = a.float(), b.float()  # noqa: PLW2901
        if not torch.equal(a.isfinite(), b.isfinite()):
            return math.inf
        a, b = (t.nan_to_num(0.0, 0.0, 0.0) for t in (a, b))  # noqa: PLW2901
        worst = max(worst, float((a - b).abs().max()) / max(float(b.abs().max()), 1e-6))
    return worst


def _boxes(net: nn.Module) -> tuple[list[nn.Module], list[Any]]:
    """The modules of `net` and the containers that a forward may read or change: attributes, dicts, lists, configs."""
    seen, modules, boxes = set(), [], []
    todo: list[Any] = [net]
    while todo:
        v = todo.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        if isinstance(v, nn.Module):
            modules.append(v)
            boxes.append(vars(v))
            todo.extend(x for k, x in vars(v).items() if k not in _UNREAD)
        elif isinstance(v, (dict, list, tuple, set, deque)):
            boxes.append(v)
            todo.extend(v.values() if isinstance(v, dict) else v)
        elif hasattr(v, "__dict__") and type(v).__module__.partition(".")[0] not in _OPAQUE and not callable(v):
            boxes.append(vars(v))
            todo.append(vars(v))
        if len(seen) > _ENTRIES:
            msg = f"{type(net).__name__} holds more than {_ENTRIES} objects"
            raise ValueError(msg)
    return modules, boxes


class _State:
    """What the modules of a network hold: each attribute and entry, and the memory of each tensor."""

    def __init__(self, net: nn.Module) -> None:
        self._modules, boxes = _boxes(net)
        self._handles = RemovableHandle.next_id
        self.hooked = self._has_hooks()
        self._vars = [b for b in boxes if isinstance(b, dict) and tuple(b)[: len(_OWN)] == _OWN]  # modules
        known = set(map(id, self._vars))
        self._empty = [b for b in boxes if not b]
        self._dicts = [b for b in boxes if b and isinstance(b, dict) and id(b) not in known]
        self._others = [b for b in boxes if b and not isinstance(b, dict)]
        self._held = list(self._read())  # kept alive
        self._tensors: list[torch.Tensor] = []
        self._storages: list[Any] = []
        self.add(t for t in self._held if isinstance(t, torch.Tensor))
        self._versions = self._read_versions()

    def add(self, tensors: Iterable[torch.Tensor]) -> None:
        """Follow these tensors too."""
        new = [t for t in tensors if t.layout is torch.strided]  # a sparse one has no address
        self._tensors += new
        self._storages += [t.untyped_storage() for t in new]  # a graph reads them until its last replay
        self._places = list(map(torch.Tensor.data_ptr, self._tensors))

    def _has_hooks(self) -> bool:
        ours = torch_module._global_forward_hooks or torch_module._global_forward_pre_hooks  # noqa: SLF001
        return bool(ours) or any(map(hooked, self._modules))

    def _read(self) -> Iterable[Any]:
        """Every attribute and entry, in C loops: each replay does this (0.1 ms for 250 modules)."""
        chain = itertools.chain.from_iterable
        end = itertools.repeat(None)
        return itertools.chain(
            chain(map(_READ, self._vars)),
            chain(map(itertools.islice, map(dict.values, self._vars), itertools.repeat(len(_OWN)), end)),
            chain(map(dict.values, self._dicts)),
            *self._others,
            (_END,),
        )

    def _read_versions(self) -> list[int]:
        return [t._version for t in self._tensors if not t.is_inference()]  # noqa: SLF001 - an inference tensor has none

    def same(self, *, values: bool = False) -> bool:
        """Whether the modules hold the same objects (or equal numbers) in the same memory, `values`: unwritten."""
        if RemovableHandle.next_id != self._handles:  # a hook was registered somewhere
            self._handles = RemovableHandle.next_id
            if self._has_hooks():
                return False
        if any(self._empty):
            return False
        if not all(map(operator.is_, self._read(), self._held)):
            now = list(self._read())
            if len(now) != len(self._held) or not all(map(_equal, now, self._held)):
                return False
        if list(map(torch.Tensor.data_ptr, self._tensors)) != self._places:
            return False
        return not values or self._read_versions() == self._versions


def _equal(a: object, b: object) -> bool:
    if type(a) is tuple and type(b) is tuple:  # exact type: not a module
        return len(a) == len(b) and all(map(_equal, a, b))
    same_type = type(a) is type(b)  # exact type: not a module
    return a is b or (same_type and isinstance(a, (int, float, str, torch.Size)) and a == b)


class _Reads(TorchDispatchMode):
    """Collects the tensors that a captured forward reads and did not make itself; raises where a replay is no call."""

    def __init__(self) -> None:
        super().__init__()
        self.tensors: dict[int, torch.Tensor] = {}
        self._made: set[int] = set()

    def __torch_dispatch__(self, func: Any, types: object, args: tuple = (), kwargs: dict | None = None) -> Any:  # noqa: ANN401
        kwargs, schema = kwargs or {}, func._schema.arguments  # noqa: SLF001
        out = func(*args, **kwargs)
        slots = *zip(schema, args, strict=False), *((a, kwargs.get(a.name)) for a in schema)
        written = [v for a, v in slots if a.alias_info is not None and a.alias_info.is_write]
        trees = (args, kwargs), written, out
        read, written, made = ([t for t in tree_leaves(tree) if isinstance(t, torch.Tensor)] for tree in trees)
        if "copy" in func.name() and len({t.device.type for t in (*read, *made)}) > 1:
            msg = "the forward copies between host and GPU memory"  # a replay would use the same host address
            raise RuntimeError(msg)
        if any(t.untyped_storage()._cdata not in self._made for t in written):  # noqa: SLF001
            msg = "the forward writes into a tensor that it did not make"
            raise RuntimeError(msg)
        for t in read:
            if (at := t.untyped_storage()._cdata) not in self._made:  # noqa: SLF001
                self.tensors.setdefault(at, t.detach())
        self._made.update({t.untyped_storage()._cdata for t in made} - self.tensors.keys())  # noqa: SLF001
        return out


def _followed(image: torch.Tensor) -> bool:
    """Whether something follows PyTorch's operations here: a trace, a transform, a mode, the caller's CUDA graph."""
    return (
        torch.jit.is_tracing()
        or torch._C._len_torch_dispatch_stack() > 0  # noqa: SLF001
        or torch._C._functorch.peek_interpreter_stack() is not None  # noqa: SLF001
        or type(image).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__
        or torch.cuda.is_current_stream_capturing()
    )


class Calls:
    """How a patched model on CUDA is called (see the module docstring)."""

    # as every `load` model: locks, the device, no autocast, cuDNN and SDPA as tested, graph admission
    _session, _graph_admission, _scratch = Model._session, Model._graph_admission, Model._scratch  # noqa: SLF001
    _runner = Runner  # its defaults

    def __init__(self, backend: Backend, libs: tuple[str, ...], report: dict[str, Any]) -> None:
        """`libs`: the kernel libraries whose functions stand in for PyTorch's during a call."""
        for name in libs:  # an unpickled model's are not loaded yet
            importlib.import_module(f"fastforks.kernels.{name}").load(torch.device(backend.device))
        self.backend, self.libs, self.report = backend, libs, report
        self._device = torch.device(backend.device)
        self._torch_ops = ops_of(libs, every=True)
        self._lock = threading.Lock()
        self._shapes: set[tuple[object, ...]] = set()  # AMD GPUs: `_note_shapes`
        self._new_shapes = 2
        self._graph_settings: tuple[bool | str, ...] = ()
        self._net: nn.Module | None = None
        self._run: Callable[[torch.Tensor], Any] = _no_call
        self._steady: set[object] = set()  # shapes with a call that left the modules as they were
        self._unsteady = 0  # calls since then
        self._states: dict[object, _State] = {}  # per graph
        self._graphs: GraphCache | None = GraphCache(self._forward)

    def __reduce__(self) -> tuple[Any, ...]:
        """A copied or unpickled model starts without graphs."""
        return type(self), (self.backend, self.libs, self.report)

    def _warn_if_forked(self) -> None:
        """PyTorch itself refuses CUDA in a forked process."""

    def _warn_if_spilled(self) -> None:
        """Only for `load` models: `Model._session` calls it on Windows after each CUDA call."""

    def __call__(
        self, fast: FastModel, key: str | None, image: torch.Tensor, inputs: tuple[tuple, dict], *, native: bool
    ) -> Any:  # noqa: ANN401 - network-dependent tensor tree
        """`fast._run(key, image, inputs)`, in float32 unless `native`."""

        def run(x: torch.Tensor) -> Any:  # noqa: ANN401
            y = fast._run(key, x, inputs)  # noqa: SLF001
            return y if native else mapped(y, to_float)

        if _followed(image) or "_is_replica" in vars(fast):  # `nn.DataParallel`: other weights at each call
            return run(image)
        if self.backend.mode == "portable" and torch.is_grad_enabled():  # differentiable
            with torch.cuda.device(self._device), _no_autocast(self._device):
                return run(image)
        graph = not (native or any(inputs)) and image.is_floating_point() and image.device == self._device
        # normal tensors, also for a caller in inference mode: outputs can feed a head that is being trained
        _note_shapes(self, (image,), {})
        with self._session(), torch.inference_mode(False), torch.no_grad():
            if self._net is not fast.net:
                self._forget()
                self._net = fast.net
            self._run = run
            try:
                return checked(self._graphed if graph else run, image.as_subclass(torch.Tensor))
            finally:
                self._run = _no_call

    def _graphed(self, image: torch.Tensor) -> Any:  # noqa: ANN401
        """The output from a graph, or from the network while the shape has none."""
        key, graphs = (image.dtype, tuple(image.shape)), self._graphs
        if graphs is None or not graph_replay_allowed() or graphs.rejected(key):
            return self._run(image)
        if not graphs.measures() and image.numel() > _GRAPH_NUMEL:
            return self._run(image)
        if key in self._steady:
            out = self._replay(graphs, key, image)
            return self._run(image) if out is None else out
        self._unsteady += 1
        if self._unsteady > _LOOKS and self._unsteady % _SHAPES:  # a network that keeps changing: look now and then
            return self._run(image)
        try:
            before = _State(self._net)  # ty: ignore[invalid-argument-type] - set by the call
        except Exception as e:  # noqa: BLE001 - whatever a user's module holds
            self._stop(f"the network's state cannot be followed ({type(e).__name__}: {e})")
            return self._run(image)
        out = self._run(image)
        if before.same(values=True) and not before.hooked:
            if len(self._steady) >= _SHAPES:
                self._steady.clear()
            self._steady.add(key)
            self._unsteady = 0
        return out

    def _replay(self, graphs: GraphCache, key: object, image: torch.Tensor) -> Any:  # noqa: ANN401
        known = self._states.get(key)
        out = graphs.run(key, image, post=_copied)
        if key not in graphs.graphs:
            return out
        state = self._states[key]
        if not state.same():  # looked at while the GPU computes
            if state is known:  # the caller changed the network: start over
                self._forget()
            else:
                self._stop("the network's forward changes its own modules")
            return None
        if state is not known:
            other = 1 - image
            replay = graphs.run(key, other, post=_copied)
            if replay is not None and difference(replay, self._run(other)) > FAR:
                self._stop("a replay did not compute what the network does")
                return None
            torch.cuda.empty_cache()  # the graph has its own memory
        return out

    def _forward(self, image: torch.Tensor) -> Any:  # noqa: ANN401 - `GraphCache`'s forward
        if not torch.cuda.is_current_stream_capturing():
            return self._run(image)
        held = self._graphs.graphs if self._graphs else ()
        state = _State(self._net)  # ty: ignore[invalid-argument-type] - set by the call
        with _Reads() as reads:
            out = self._run(image)
        mapped(out, to_float, _plain)
        reads.tensors.pop(image.untyped_storage()._cdata, None)  # noqa: SLF001 - the graph's own input
        retain_for_cuda_graph(*reads.tensors.values())
        state.add(reads.tensors.values())  # also those of closures
        key = image.dtype, tuple(image.shape)
        self._states = {k: s for k, s in self._states.items() if k in held} | {key: state}
        return out

    def _stop(self, why: str) -> None:
        self._forget()
        self._graphs = None
        self.report["cuda_graphs"] = f"off: {why}"
        log.warning("patched model without CUDA graphs: %s", why)

    def _forget(self) -> None:
        self._steady.clear()
        self._states.clear()
        if self._graphs is not None:
            self._graphs.release(forget=False)

    _release = _forget  # for `_graph_admission`

    def release(self) -> None:
        """Free the CUDA graphs and their memory."""
        with _GPU_CALLS, self._lock:
            self._forget()


def _no_call(_image: torch.Tensor) -> None:
    msg = "outside a call"
    raise RuntimeError(msg)


def _copied(y: object) -> object:
    return mapped(y, _fresh)


def serve(  # noqa: PLR0913 - what `optimize` was asked for
    model: nn.Module, build: Callable[..., FastModel], mode: str, *, fp16: bool, strict: bool, unknown: bool
) -> FastModel:
    """`build(model, mode)`, called as a `load` model is, and in float32 if its float16 outputs are wrong.

    A network's activations can exceed the range of float16, which ends in wrong numbers without an error. `strict`:
    raises then. `unknown`: no pass was written for the network, see `_serve_unknown`.
    """
    if unknown and mode == "kernels":
        return _serve_unknown(model, build, strict=strict)
    spare, why = None, _NO_IMAGE
    if fp16:
        try:
            spare = _shared_copy(model)
        except Exception as e:  # noqa: BLE001 - whatever a user's module does not let itself be copied for
            why = f"the model cannot be copied ({type(e).__name__})"
    fast = _with_calls(build(model, mode=mode, fp16=fp16))
    if not fp16:
        return fast
    error = None if spare is None else _fp16_error(fast, spare)
    if spare is not None and error is not None and error > FAR:
        msg = f"{type(model).__name__}: float16 outputs on test images are {_far(error)}"
        _restore(model, spare)
        del fast, spare
        if strict:
            msg += "; use mode='portable', dtype='float32'"
            raise BackendUnavailableError(msg)
        log.warning("%s; using portable float32", msg)
        fast = _with_calls(build(model, mode="portable", fp16=False))
        fast.report["fp16_check"] = f"failed ({_far(error)}): runs in float32"
    else:
        fast.report["fp16_check"] = f"not run: {why}" if error is None else f"{error:.1e} off float32 on test images"
        del spare
    return _settled(fast)


def _serve_unknown(model: nn.Module, build: Callable[..., FastModel], *, strict: bool) -> FastModel:
    """`serve` on kernels if that gives the outputs of the float32 network, else portable (`strict`: raises).

    The passes match patterns and can take code that nobody has seen for something else. So the outputs must be as close
    as float16 allows, for which `torch.autocast` is the measure.
    """
    fast = None
    try:
        spare = _shared_copy(model)
    except Exception as e:  # noqa: BLE001 - whatever a user's module does not let itself be copied for
        refused = f"the model cannot be copied for a comparison with float32 ({type(e).__name__})"
    else:
        try:
            fast = _with_calls(build(model, mode="kernels", fp16=True))
            error, usual = _errors(fast, spare)
            refused = _refused(error, usual)
            fast.report["fp16_check"] = f"{error or 0:.1e} off float32 on test images"
            fast.report["kernels_check"] = f"passed (torch.autocast: {usual:.1e} off float32)"
        except Exception as e:  # noqa: BLE001 - as good as a wrong output
            refused = f"the kernels failed ({type(e).__name__}: {str(e)[:200]})"
        if not refused and fast is not None:
            del spare
            return _settled(fast)
        _restore(model, spare)
        del fast, spare
    if strict:
        msg = f"{type(model).__name__}: {refused}; use mode='portable'"
        raise BackendUnavailableError(msg)
    fast = serve(model, build, "portable", fp16=True, strict=False, unknown=True)
    fast.report["kernels_check"] = f"failed: {refused}"
    if fast.backend.dtype == "float16":  # else its own WARNING
        log.warning("%s: %s; using portable", type(model).__name__, refused)
    return fast


def _refused(error: float | None, usual: float) -> str:
    """Why the outputs of an unknown network on kernels are not trusted ("": they are)."""
    if error is None:
        return f"kernels need a comparison with float32, and {_NO_IMAGE}"
    if error <= min(FAR, max(_ROUNDING, _MARGIN * usual)):
        return ""
    return f"outputs of the kernels on test images are {_far(error)}"


def _settled(fast: FastModel) -> FastModel:
    gc.collect()  # the fold's copies are reference cycles
    torch.cuda.empty_cache()  # the float32 weights
    return fast


def _far(error: float) -> str:
    return "not finite" if math.isinf(error) else f"{error:.0%} off float32"


def _restore(model: nn.Module, spare: nn.Module) -> None:
    """Make `model` what it was: the passes gave it other weights and forwards."""
    vars(model).clear()
    vars(model).update(vars(spare))
    model.__class__ = type(spare)


def _with_calls(fast: FastModel) -> FastModel:
    libs = []
    if fast.mode == "kernels":
        device = torch.device(fast.backend.device)
        tags = list(fast.backend.kernels)
        for name in _STAND_INS:
            lib = importlib.import_module(f"fastforks.kernels.{name}")
            try:
                tags.append(lib.load(device).tag)
            except BackendUnavailableError as e:
                log.info("%s: %s", type(fast.original).__name__, e)
                continue
            libs.append(name)
            if name == "cudnn_hacc":
                lib.route_patches(fast.net)
        fast.backend = dataclasses.replace(fast.backend, kernels=tuple(dict.fromkeys(tags)))
        libs.append("fvm_conv")
    fast._calls = Calls(fast.backend, tuple(libs), fast.report)  # noqa: SLF001
    return fast


def _shared_copy(model: nn.Module) -> nn.Module:
    """A copy of `model` on the same weight storage: passes that give `model` new weights leave the copy as it is."""
    memo: dict[int, Any] = {id(p): nn.Parameter(p.data, p.requires_grad) for p in model.parameters()}
    memo |= {id(b): b.detach() for b in model.buffers()}
    return copy.deepcopy(model, memo)


def _kinds(y: object) -> object:
    """The types of an output tree; a traced graph returns a plain dict for an `OrderedDict`."""
    if isinstance(y, dict):
        kind = dict if type(y) is OrderedDict else type(y)  # exact type: not a module
        return kind, {k: _kinds(v) for k, v in y.items()}
    return (type(y), [_kinds(v) for v in y]) if isinstance(y, (tuple, list)) else type(y)


def _test_images(n: int, channels: int, h: int, w: int, device: torch.device) -> list[torch.Tensor]:
    """Noise and checkerboards: fine patterns of full contrast reach the widest ranges of a CNN."""
    noise = torch.randn(n, channels, h, w, device=device, generator=torch.Generator(device).manual_seed(0))
    cells = torch.arange(h, device=device)[:, None], torch.arange(w, device=device)[None]
    return [noise, *(((cells[0] // k + cells[1] // k) % 2 * 4.0 - 2).expand_as(noise) for k in (1, 4))]


def _test_calls(original: nn.Module, device: torch.device, *, shapes: bool) -> list[tuple[tuple, dict, Any]]:
    """Arguments and keywords of test calls with the outputs of `original`, at the first size that fits it.

    A network of several images gets different ones of one size. `shapes`: also a batch of two and a wide image, where
    `original` takes them.
    """
    modules = list(original.modules())
    own = next((s for m in modules for n in ("img_size", "image_size") if (s := getattr(m, n, None))), None)
    cfg = getattr(original, "pretrained_cfg", None) or {}
    sides = [own if isinstance(own, (tuple, list)) else (own, own)] if own else []
    sides += [tuple(cfg["input_size"][1:])] if isinstance(cfg, dict) and "input_size" in cfg else []
    channels = next((m.in_channels for m in modules if isinstance(m, nn.Conv2d)), 3)
    parameters = inspect.signature(original.forward).parameters
    needed = [p for p in parameters.values() if p.default is p.empty and p.kind is p.POSITIONAL_OR_KEYWORD]

    def call(x: torch.Tensor) -> list[tuple[tuple, dict, Any]]:
        more = (x.roll(i, -1) * (1 - 0.1 * i) for i in range(1, len(needed)))
        args, kwargs = ((), {"pixel_values": x}) if "pixel_values" in parameters else ((x, *more), {})
        try:
            want = original(*args, **kwargs)
            mapped(want, to_float, _plain)  # `difference` sees every output
        except Exception:  # noqa: BLE001 - another size may fit
            return []
        return [(args, kwargs, want)]

    for h, w in [*sides, *((s, s) for s in _SIDES)]:
        first, *others = _test_images(1, channels, h, w, device)
        if calls := call(first):
            if shapes:
                others += [_test_images(n, channels, h, side, device)[0] for n, side in ((2, w), (1, 2 * w))]
            return calls + [c for x in others for c in call(x)]
    return []


def _fp16_error(fast: FastModel, original: nn.Module) -> float | None:
    """`difference` of `fast` from the float32 network `original` on test images; None if no image fits it."""
    device = torch.device(fast.backend.device)
    with torch.no_grad(), torch.cuda.device(device), _no_autocast(device), graph_request(allow_replay=False):
        calls = _test_calls(original, device, shapes=False)
        try:
            return max((difference(fast(*args, **kwargs), want) for args, kwargs, want in calls), default=None)
        except Exception as e:  # noqa: BLE001 - as good as a wrong output
            log.warning("the patched model fails on a test image: %s: %s", type(e).__name__, e)
            return math.inf


def _errors(fast: FastModel, original: nn.Module) -> tuple[float | None, float]:
    """`_fp16_error` on more shapes and with the types of the outputs; that of `original` under `torch.autocast`."""
    device, error, usual = torch.device(fast.backend.device), None, 0.0
    with torch.no_grad(), torch.cuda.device(device), _no_autocast(device), graph_request(allow_replay=False):
        calls = _test_calls(original, device, shapes=True)
        if len(calls) > 1 and difference(calls[0][-1], calls[1][-1]) == 0:  # e.g. a head of zeros: it hides any error
            return None, usual
        for args, kwargs, want in calls:
            got = fast(*args, **kwargs)
            error = max(error or 0.0, difference(got, want) if _kinds(got) == _kinds(want) else math.inf)
            with contextlib.suppress(Exception), torch.autocast("cuda", torch.float16):
                usual = max(usual, difference(original(*args, **kwargs), want))
    return error, usual


def _kinds(y: object) -> object:
    """The types of an output tree; a traced graph returns a plain dict for an `OrderedDict`."""
    if isinstance(y, dict):
        kind = dict if type(y) is OrderedDict else type(y)  # exact type: not a module
        return kind, {k: _kinds(v) for k, v in y.items()}
    return (type(y), [_kinds(v) for v in y]) if isinstance(y, (tuple, list)) else type(y)
