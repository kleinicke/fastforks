"""Our kernels in place of `torch.nn.functional`'s functions while a `kernels` model runs.

A network reaches `F.linear`, `F.layer_norm` or `F.scaled_dot_product_attention` in many ways: `nn.LayerNorm`,
`nn.MultiheadAttention`, timm, transformers, its own code. All of them look the function up in `torch.nn.functional`
at the call, so during a model call (`Model._session`) the names there hold the drop-ins of the card's kernel
libraries (`TORCH_OPS` in `kernels/fvm_conv`, `torch_ln`, `flash_hacc` and `torch_resize`: the same signature;
PyTorch's own kernel for whatever ours do not take). PyTorch's fast path of `nn.MultiheadAttention` and
`nn.TransformerEncoderLayer` calls none of them and is off while `F.linear` is ours (with PyTorch's, it is the faster
way).
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import threading
from typing import TYPE_CHECKING, Any

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping

    import torch
else:
    torch = lazy("torch")

__all__ = ["Ops", "ops_of", "swapped"]

Ops = dict[str, "Callable[..., torch.Tensor]"]


def ops_of(libs: Iterable[str], *, every: bool = False) -> Ops:
    """The `torch.nn.functional` names that the kernel libraries `libs` replace, with their functions.

    They leave short calls, which end before the host has launched the next one, to PyTorch's kernels (10 us less host
    time). `every`: not these either, for models with CUDA graphs: a replay must compute what the eager call does.
    """
    found: Ops = {}
    for name in libs:
        found.update(getattr(importlib.import_module(f"fastforks.kernels.{name}"), "TORCH_OPS", {}))
    if not every or not found.keys() - {"linear", "max_pool2d"}:  # `fuse_linears` has the `nn.Linear`s: 1 us less
        found.pop("linear", None)
    return {name: functools.partial(f, every=True) for name, f in found.items()} if every else found


@functools.lru_cache(maxsize=256)  # made once, not at each model call
def _on_thread(ours: Callable[..., Any], theirs: Callable[..., Any], thread: int) -> Callable[..., Any]:
    """`ours` on the thread `thread`, `theirs` on every other one (the caller's own torch code)."""

    @functools.wraps(theirs)
    def call(*args: object, **kwargs: object) -> object:
        return (ours if threading.get_ident() == thread else theirs)(*args, **kwargs)

    return call


@contextlib.contextmanager
def swapped(ops: Mapping[str, Callable[..., torch.Tensor]]) -> Generator[None]:
    """Hold `ops` in `torch.nn.functional`; the names are process-global, so callers hold `_core.model._GPU_CALLS`."""
    # code that `torch.fx` generated calls the builtin attention by its own path
    modules = (torch.nn.functional, torch._C._nn)  # noqa: SLF001
    old = [(m, name, getattr(m, name)) for m in modules for name in ops if hasattr(m, name)]
    fast, thread = torch.backends.mha.get_fastpath_enabled(), threading.get_ident()
    torch.backends.mha.set_fastpath_enabled(fast and "linear" not in ops)
    try:
        for m, name, theirs in old:
            setattr(m, name, _on_thread(ops[name], theirs, thread))
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
        for m, name, theirs in old:
            setattr(m, name, theirs)
