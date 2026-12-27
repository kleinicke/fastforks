"""Torch on demand: a module stand-in that imports the real module on first use, and steps run after an import.

An MLX run on a warm conversion cache never touches torch, so the modules on that path refer to torch through
`lazy("torch")` (and `lazy("torch.nn.functional")`, ...) instead of importing it. The stand-in imports the module on
the first attribute access, so a torch mode pays the import where it used to (at load) and an MLX run never does::

    if TYPE_CHECKING:
        import torch
    else:
        torch = lazy("torch")

Class bodies, decorators and default arguments run at import: they must not touch the stand-in (a `torch.nn.Module`
base class belongs in a module only torch modes import, or behind a function).

`after_import("torch", step)` runs `step` right after whoever imports torch (now, if it already is): the
`torch.serialization.add_safe_globals` registrations of the result types.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.abc
import importlib.machinery
import inspect
import sys
import threading
import types
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

__all__ = ["after_import", "fx_wrap_frees_frames", "import_torchvision", "imported", "lazy"]


class _Lazy(types.ModuleType):
    """A module that imports `name` on its first attribute access and forwards every access to it."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.__dict__["_ff_target"] = None

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - the real module's attribute
        target = self.__dict__["_ff_target"]
        if target is None:
            if name.startswith("__"):  # introspection (copy, pickle, doctest) on a stand-in never imported
                raise AttributeError(name)
            try:
                target = importlib.import_module(self.__name__)
            except ModuleNotFoundError as e:
                if e.name != self.__name__.partition(".")[0]:
                    raise
                msg = (
                    f"{e.name!r} is not installed, and this model, device or first-time conversion needs it: "
                    f"install PyTorch (`pip install {e.name}`), or run a ported MLX model from its conversion cache"
                )
                raise ImportError(msg, name=e.name) from e
            self.__dict__["_ff_target"] = target
            _rebind(self, target)
        return getattr(target, name)

    def __repr__(self) -> str:
        return f"<lazy module {self.__name__!r}>"


_STANDINS: dict[str, _Lazy] = {}


def _rebind(standin: _Lazy, target: types.ModuleType) -> None:
    """Point the module globals that hold `standin` at the imported module.

    Every access through the stand-in is a Python `__getattr__` call, and a model call reads `torch.*` many times.
    Once imported, the globals hold the real module, as `import torch` would.
    """
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict) or not str(namespace.get("__name__", "")).startswith("fastforks"):
            continue
        for key, value in list(namespace.items()):
            if value is standin:
                namespace[key] = target


def lazy(name: str) -> Any:  # noqa: ANN401 - stands for the module
    """A stand-in for module `name` that imports it on first use (one per name); the module itself once imported."""
    standin = _STANDINS.get(name)
    if standin is None:
        standin = _STANDINS[name] = _Lazy(name)
    target = standin.__dict__["_ff_target"]
    return standin if target is None else target


def imported(name: str = "torch") -> types.ModuleType | None:
    """Module `name` if something imported it already, else `None` (never imports it)."""
    return sys.modules.get(name)


_currentframe = inspect.currentframe
_wrap_frames: list[types.FrameType] = []
_watching = 0  # nested and parallel `fx_wrap_frees_frames` blocks
_watch_lock = threading.Lock()


def _watched_currentframe() -> types.FrameType | None:
    frame = sys._getframe(1)  # noqa: SLF001 - what `inspect.currentframe` returns
    if _watching and frame.f_code.co_name == "wrap" and frame.f_globals.get("__name__") == "torch.fx._symbolic_trace":
        _wrap_frames.append(frame)
    return frame


@contextlib.contextmanager
def fx_wrap_frees_frames() -> Generator[None]:
    """`torch.fx.wrap` calls in this block (torch's and torchvision's imports) leave no reference cycle.

    Before torch 2.15 `wrap` keeps its own frame in a local. That cycle holds the locals of every caller until gc runs:
    of the whole stack above a lazy import, with the model that is being loaded and its GPU memory.
    """
    global _watching  # noqa: PLW0603
    with _watch_lock:
        _watching += 1
        inspect.currentframe = _watched_currentframe  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        with _watch_lock:
            _watching -= 1
            if not _watching:
                inspect.currentframe = _currentframe
        while _wrap_frames:
            with contextlib.suppress(IndexError, RuntimeError):  # another thread took it, or still runs it
                _wrap_frames.pop().clear()


# `torch._dynamo` is always here: it calls `torch.fx.wrap`, and a model call or `torch.compile` can import it
_AFTER: dict[str, list[Callable[[], None]]] = {} if "torch._dynamo" in sys.modules else {"torch._dynamo": []}


class _Imported(importlib.abc.MetaPathFinder):
    """Runs the waiting `_AFTER[name]` steps right after module `name` is imported, by whoever imports it."""

    def find_spec(self, name: str, path: Any, target: Any = None) -> Any:  # noqa: ANN401 - the finder protocol
        if name not in _AFTER:
            return None
        spec = None
        for finder in sys.meta_path:  # the regular finders after this one: a blocking finder before it still blocks
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        run = spec.loader.exec_module

        def exec_module(module: Any) -> None:  # noqa: ANN401 - the loader protocol
            with fx_wrap_frees_frames():
                run(module)
            for step in _AFTER.pop(name, ()):
                step()

        spec.loader.exec_module = exec_module  # ty: ignore[invalid-assignment] - this spec's own loader instance
        return spec


_FINDER = _Imported()
sys.meta_path.insert(0, _FINDER)


def after_import(name: str, step: Callable[[], None]) -> None:
    """Run `step` now if module `name` is imported, else right after its import."""
    if name in sys.modules:
        step()
        return
    _AFTER.setdefault(name, []).append(step)
    with contextlib.suppress(ValueError):
        sys.meta_path.remove(_FINDER)
    sys.meta_path.insert(0, _FINDER)


def import_torchvision(name: str = "torchvision") -> types.ModuleType:
    """`importlib.import_module(name)` without `torch._dynamo`, which takes 0.7 s of every process.

    torchvision/ops/roi_align.py (0.29) imports one function from there and calls it only in deterministic mode. While
    torchvision is imported, a stand-in takes the place of that module and loads the real one when it is used.
    """
    utils = "torch._dynamo.utils"
    if "torch._dynamo" in sys.modules or name in sys.modules:
        return importlib.import_module(name)
    standin = types.ModuleType(utils)

    def real(attribute: str) -> Any:  # noqa: ANN401 - the real module's attribute
        if attribute.startswith("__"):  # `inspect` asks every module for its `__file__` while torchvision is imported
            raise AttributeError(attribute)
        if sys.modules.get(utils) is standin:
            del sys.modules[utils]
        return getattr(importlib.import_module(utils), attribute)

    def is_compile_supported(device_type: str) -> bool:
        return real("is_compile_supported")(device_type)

    # `__getattr__`: another thread may import dynamo in the meantime
    standin.__dict__.update(__getattr__=real, is_compile_supported=is_compile_supported)
    sys.modules[utils] = standin
    try:
        return importlib.import_module(name)
    finally:
        if sys.modules.get(utils) is standin:
            del sys.modules[utils]
