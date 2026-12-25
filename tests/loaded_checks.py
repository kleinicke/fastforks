"""Checks on a model `test_golden.test_gpu` has loaded anyway: loading 600 models once per check took hours."""

from __future__ import annotations

import dataclasses
import gc
import warnings
import weakref
from typing import Any

import torch
from torch import nn

import family_smoke
from fastforks._core.bench import bench_inputs
from fastforks._core.errors import InputError
from fastforks.shared.cuda_graphs import graph_request

MIB = 2**20
# kernels models that hold more memory than the portable model right after the load, with the reason
HOLDS_MORE = {
    "metric3d-vit-large@1": "load-time only: kernels prepares its buffers at load, run peak within 2 % of portable's",
    "gimm-vfi-r@1": "load-time only (RAFT engine copies of the encoders, 115 vs 76 MiB since kernels rounds O42-O44): "
    "run peaks are below portable's (1618 vs 1674 MiB small, 5362 vs 10400 MiB large)",
    "selective-igev-eth3d-finetune@1": "tiny weights; the kernels run peak is below portable's (363 vs 416 MiB)",
}
_PORTABLE: dict[str, int] = {}  # ref -> bytes the portable model holds, measured earlier in this process
_DEFAULTS = {model_id for _task, model_id in family_smoke.default_models()}


def held_modules(obj: Any, depth: int = 3, seen: set[int] | None = None) -> list[nn.Module]:
    """The modules an object holds, through attributes, lists, tuples and dicts."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth < 0:
        return []
    seen.add(id(obj))
    if isinstance(obj, nn.Module):
        return [obj]
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        items = list(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (type, torch.Tensor)):
        items = list(vars(obj).values())
    else:
        return []
    return [m for v in items for m in held_modules(v, depth - 1, seen)]


def _allocated() -> int:
    """Allocated bytes without the cuBLAS workspaces, which some loaders clear and no model owns."""
    getattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None)()
    return torch.cuda.memory_allocated()


def before_load() -> int:
    """The baseline of `memory_problems`."""
    gc.collect()
    torch.cuda.empty_cache()
    return _allocated()


def memory_problems(ref: str, mode: str, base: int) -> list[str]:
    """Right after the load: kernels hold at most the portable model's memory, plus 10 % and 16 MiB (padded filters)."""
    held = _allocated() - base
    if mode == "portable":
        _PORTABLE[ref] = held
    portable = _PORTABLE.get(ref)
    if mode == "portable" or portable is None or ref in HOLDS_MORE or held <= 1.1 * portable + 16 * MIB:
        return []
    return [f"kernels hold {held / MIB:.0f} MiB after the load, portable {portable / MIB:.0f} MiB"]


def weights(model: Any) -> list[tuple[weakref.ref[torch.Tensor], int]]:
    """Weak references to the network's parameters and buffers, with their bytes, for `leaked`."""
    tensors = {id(t): t for m in held_modules(model) for t in (*m.parameters(), *m.buffers())}
    return [(weakref.ref(t), t.nbytes) for t in tensors.values()]


def leaked(refs: list[tuple[weakref.ref[torch.Tensor], int]]) -> list[str]:
    """After the model is gone: weights still alive hang in a reference cycle until the garbage collector runs."""
    held = sum(n for r, n in refs if r() is not None)
    if held <= MIB:
        return []
    return [f"{held / MIB:.0f} MiB of weights outlive the model: find the reference cycle (`_core/patch.py`)"]


def problems(model: Any) -> list[str]:
    """BatchNorms of the network that overflow, and for the first variant of a family two calls at another size."""
    bad = [f"fold this BatchNorm before the float16 cast: {b}" for b in bad_batchnorms(model)[:5]]
    if model.variant.id in _DEFAULTS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bad += family_smoke.call_problems(model)
            bad += size_cache_problems(model)
    return bad


def size_cache_problems(model: Any, first: int = 9, more: int = 4, wider: int = 1) -> list[str]:
    """Tables kept for every input size: `more` new sizes add over 1 MiB after `first` sizes (bounded caches are full).

    Without CUDA graphs: a model that rounds its input sees a size twice, and up to two graphs are kept. From large to
    small: a full bounded cache then only shrinks, except in a model that resizes to a size of its own (Grounding DINO:
    the shortest side to 800, 490 to 494 MiB in turn). So the end counts against the most held during the first sizes;
    a cache without a bound holds the most at their end. Growth is checked once more with sizes `wider` apart: a model
    that rounds its input (MegaFlow) has seen only a few grids by then, and a bounded cache of them is not full.
    """
    size = family_smoke._size(model)
    step = max(model.size_range().multiple, 8) * wider
    most = 0
    for i in range(first + more):
        k = first + more - 1 - i
        args, kw = bench_inputs(
            model, dataclasses.replace(size, height=size.height + k * step, width=size.width + k * step)
        )
        try:
            with graph_request(allow_replay=False):
                model(*args, **kw)
        except InputError:  # takes one size only
            return []
        except torch.OutOfMemoryError:  # a large volume: the smaller sizes follow
            torch.cuda.empty_cache()
        del args, kw
        if i < first or i == first + more - 1:
            gc.collect()
            grown, most = _allocated() - most, max(most, _allocated())
    if grown <= MIB:
        return []
    if wider == 1:
        return size_cache_problems(model, first, more, wider=4)
    return [f"{more} more input sizes keep {grown / MIB:.1f} MiB: bound the cache that is keyed by the size"]


def bad_batchnorms(model: Any) -> list[str]:
    """`name: tensor` of every half-precision BatchNorm tensor with a non-finite value.

    Some checkpoints hold running variances far beyond the float16 range (CFNet, DEFOM-Stereo, InSPyReNet: up to
    3e10). Cast unfolded they become inf and the layer returns zeros or NaN; folded into the convolution first, in
    float32, they are harmless.
    """
    bad = []
    for root in held_modules(model._runner):
        for name, m in root.named_modules():
            if not isinstance(m, nn.modules.batchnorm._BatchNorm):  # every BatchNorm1d / 2d / 3d
                continue
            for key, t in (*m.named_buffers(recurse=False), *m.named_parameters(recurse=False)):
                if t.is_floating_point() and t.dtype != torch.float32 and not torch.isfinite(t).all():
                    bad.append(f"{name}.{key} ({int((~torch.isfinite(t)).sum())} non-finite)")
    return bad
