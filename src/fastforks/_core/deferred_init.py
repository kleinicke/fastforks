"""Parameter initialisation deferred past checkpoint loading.

A network built from upstream code initialises every parameter (`torch.nn.init`, e.g. `kaiming_uniform_` in each
`Conv2d`/`Linear`) and the checkpoint then overwrites nearly all of them: on the CPU that random fill costs ~0.1 s for a
50M-parameter stereo net and seconds for a ViT-L or a 1B-parameter network, per load. Inside `deferred_init()`,
`torch.nn.init`'s random in-place initialisers only zero the tensor (a memset, far cheaper than a random fill) and
record their call on the calling thread; the deterministic ones (`ones_`, `constant_`, ...) run as usual. When the block
ends, each recorded tensor that nothing has written to since (same version counter, same storage and still all zero,
e.g. a tensor the checkpoint lacks) is initialised then. Tensors written in place (`load_state_dict`;
`weight.data.copy_(fused)`, timm's `fuse()`), given new data (`weight.data = fused`, a reparameterisation; also a
`.to()` move or cast, which leaves an unloaded randomly initialised tensor at
zero), replaced (`load_state_dict(assign=True)`) or freed are skipped. Loaded tensors therefore hold exactly the
checkpoint's values, as before; only the random draws of tensors the checkpoint does not cover come from a later point
of the global RNG stream (they were never seeded).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import threading
import weakref
from typing import TYPE_CHECKING, Any

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence
    from types import ModuleType

    import torch
else:
    torch = lazy("torch")


__all__ = ["deferred_init", "deferred_library_inits", "skipped_init", "torch_defaults", "trunc_normal_", "twin_wanted"]

twin_wanted: contextvars.ContextVar[bool] = contextvars.ContextVar("twin_wanted", default=False)
"""Set by a port that converts the network it builds: `libnet.build` then builds the lazy twin."""

# The random in-place initialisers of `torch.nn.init` (each takes the tensor first and returns it). The deterministic
# ones (`constant_`, `ones_`, `zeros_`, `eye_`, `dirac_`) cost about as much as the memset that replaces a deferred
# call and run at once: a tensor the checkpoint lacks (a LayerScale gamma, a non-persistent buffer) then keeps its 1
# or c even when the build moves or casts it before the block ends.
_INITS = (
    "kaiming_normal_",
    "kaiming_uniform_",
    "normal_",
    "orthogonal_",
    "sparse_",
    "trunc_normal_",
    "uniform_",
    "xavier_normal_",
    "xavier_uniform_",
)

_Pending = list[
    tuple["weakref.ref[torch.Tensor]", int, "weakref.ref[torch.UntypedStorage]", "Callable[..., Any]", tuple, dict]
]

_Skipped = dict[int, tuple["weakref.ref[torch.Tensor]", int]]

# .pending: the calling thread's recorded calls, or absent outside `deferred_init`
# .skipped: the calling thread's skipped calls, or absent outside `skipped_init`
_local = threading.local()
_lock = threading.Lock()
_users = 0  # blocks (`deferred_init`, `skipped_init`) that are open, over all threads; the patch is installed while > 0
_originals: dict[str, Callable[..., Any]] = {}
_library_wrappers: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()  # installed by `deferred_library_inits`


def _deferring(name: str, fn: Callable[..., Any], *, skippable: bool = False) -> Callable[..., Any]:
    @functools.wraps(fn)
    def init(tensor: object, *args: object, **kwargs: object) -> object:
        skipped: _Skipped | None = getattr(_local, "skipped", None) if skippable else None
        if skipped is not None and isinstance(tensor, torch.Tensor) and not tensor.is_inference():
            skipped[id(tensor)] = (weakref.ref(tensor), tensor._version)  # noqa: SLF001 - torch's counter
            return tensor
        pending: _Pending | None = getattr(_local, "pending", None)
        if pending is None or not isinstance(tensor, torch.Tensor) or tensor.is_inference():
            return fn(tensor, *args, **kwargs)  # another thread, or no version counter to check later
        with torch.no_grad():
            tensor.zero_()  # a memset: tensors moved or cast before the block ends hold zeros, never stale memory
        # The storage's Python object lives exactly as long as the storage (torch preserves it), so unlike `data_ptr()`,
        # whose address the allocator can hand to the copy a `.data =` or `.to()` makes, it identifies the memory.
        storage = weakref.ref(tensor.untyped_storage())
        pending.append((weakref.ref(tensor), tensor._version, storage, fn, args, kwargs))  # noqa: SLF001
        return tensor

    init.__name__ = name
    return init


def _install() -> None:
    global _users  # noqa: PLW0603 - process-wide patch refcount
    with _lock:
        if _users == 0:
            for name in _INITS:
                _originals[name] = fn = getattr(torch.nn.init, name)
                setattr(torch.nn.init, name, _deferring(name, fn, skippable=True))
        _users += 1


def _uninstall() -> None:
    global _users  # noqa: PLW0603 - process-wide patch refcount
    with _lock:
        _users -= 1
        if _users == 0:
            for name, fn in _originals.items():
                setattr(torch.nn.init, name, fn)
            _originals.clear()


def trunc_normal_(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:  # noqa: ANN401 - forwarded as given
    """`torch.nn.init.trunc_normal_`, looked up per call: for code that imported the function by name."""
    return torch.nn.init.trunc_normal_(tensor, *args, **kwargs)


@contextlib.contextmanager
def deferred_init() -> Generator[None]:
    """Build and load a network inside this block: initialisers run only for tensors still unwritten at its end.

    Nested blocks on one thread share the outer block's record. If the block raises, nothing is initialised.

    Inference mode is off inside the block (as in a plain script): a tensor made in it is an inference tensor, which
    has no version counter to check, so its initialiser would run at once. ComfyUI runs its nodes, and so their model
    loads, in inference mode.
    """
    if getattr(_local, "pending", None) is not None:
        yield
        return
    pending: _Pending = []
    _install()
    _local.pending = pending
    try:
        with torch.inference_mode(False):  # noqa: FBT003 - positional: dynamo rejects `mode=`; lazy torch hides the allowed call from ruff
            yield
    finally:
        del _local.pending
        _uninstall()
    with torch.no_grad():
        for ref, version, storage, fn, args, kwargs in pending:
            tensor = ref()
            # a meta tensor (`mlx_port.recorded`'s skeleton, still referenced) has no values to initialise
            if tensor is None or tensor.is_meta or tensor._version != version:  # noqa: SLF001 - torch's counter
                continue
            # still zero: not written through `.data` either (`w.data.copy_(fused)` bumps no version counter; an
            # all-zero write that way cannot be told apart and is initialised)
            if tensor.untyped_storage() is storage() and not tensor.any():
                fn(tensor, *args, **kwargs)


@contextlib.contextmanager
def skipped_init() -> Generator[_Skipped]:
    """Inside this block, on this thread, `torch.nn.init`'s random initialisers do nothing at all.

    For a build whose every parameter is given a value afterwards (`fastforks.shared.mlx_wrap`: the checkpoint's
    tensors are assigned, so not even the memset of `deferred_init` is wanted). Yields the record of the skipped
    calls, `id(tensor) -> (weak reference, version counter at the call)`: a tensor still at that version when the
    block ends holds uninitialised memory and is the caller's to reject. Wins over an enclosing `deferred_init`.

    The patch of `torch.nn.init` is the one `deferred_init` installs (one lock, one count of open blocks, restored
    when the last block of any thread closes); other threads keep the ordinary initialisers throughout.
    """
    skipped: _Skipped = {}
    outer: _Skipped | None = getattr(_local, "skipped", None)
    _install()
    _local.skipped = skipped
    try:
        yield skipped
    finally:
        if outer is None:
            del _local.skipped
        else:
            _local.skipped = outer
        _uninstall()


_dt_lock = threading.Lock()
_dt_users = 0  # threads inside `torch_defaults` that found another default dtype
_dt_saved: torch.dtype | None = None  # the default dtype before the first one entered (set on entry)


@contextlib.contextmanager
def deferred_library_inits(modules: Iterable[ModuleType], names: Sequence[str]) -> Generator[None]:
    """Inside `deferred_init` or `skipped_init`: also defer the random initialisers `names` that `modules` bind by name.

    For a library's own initialisers, which bypass `torch.nn.init` (timm's `trunc_normal_`, imported by name into each
    model module). Each wraps the whole public function, so a tensor it scales or shifts after its random fill is
    recorded once, after all of it. Inside `skipped_init` they do nothing at all, like `torch.nn.init`'s (no memset
    either: for a ViT the zero fill alone touches as much memory as the weights). Outside both blocks, or
    for a module already patched by another thread's block, nothing changes (that build only initialises at once).
    """
    if getattr(_local, "pending", None) is None and getattr(_local, "skipped", None) is None:
        yield
        return
    saved: list[tuple[ModuleType, str, Callable[..., Any]]] = []
    with _lock:
        for module in modules:
            for name in names:
                fn = getattr(module, name, None)
                if callable(fn) and fn not in _library_wrappers:
                    wrapper = _deferring(name, fn, skippable=True)
                    _library_wrappers.add(wrapper)
                    setattr(module, name, wrapper)
                    saved.append((module, name, fn))
    try:
        yield
    finally:
        with _lock:
            for module, name, fn in reversed(saved):
                setattr(module, name, fn)


_AS_TESTED = contextlib.nullcontext()


def torch_defaults() -> contextlib.AbstractContextManager[None]:
    """New tensors are float32 on the CPU inside the block, whatever the caller made PyTorch's defaults.

    For builds and calls: neither may depend on `torch.set_default_dtype` or `torch.set_default_device`.
    """
    if torch.get_default_dtype() is torch.float32 and not _dt_users and torch.get_default_device().type == "cpu":
        return _AS_TESTED
    return _torch_defaults()


@contextlib.contextmanager
def _torch_defaults() -> Generator[None]:
    """The default device is the thread's, the default dtype the process's.

    The dtype is refcounted under a lock: the last thread out restores the value from before the first one entered
    (another thread making its own tensors at that moment also gets float32 defaults).
    """
    global _dt_users, _dt_saved  # noqa: PLW0603 - process-wide refcount
    with _dt_lock:
        if _dt_users == 0:
            _dt_saved = torch.get_default_dtype()
            if _dt_saved != torch.float32:
                torch.set_default_dtype(torch.float32)
        _dt_users += 1
    try:
        with _AS_TESTED if torch.get_default_device().type == "cpu" else torch.device("cpu"):
            yield
    finally:
        with _dt_lock:
            _dt_users -= 1
            if _dt_users == 0 and _dt_saved is not None and _dt_saved != torch.float32:
                torch.set_default_dtype(_dt_saved)
