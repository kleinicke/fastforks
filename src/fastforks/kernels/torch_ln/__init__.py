"""fp16 LayerNorm over the last dim, bit-equal to `F.layer_norm` (PyTorch's vectorized CUDA kernel) in one warp a row.

PyTorch's kernel runs one 128-thread block a row and reads the row twice: [5184, 1024] 37 us on an RTX 5060 Ti, three
times a copy of the same tensor. Here one warp plays the block's four warps in registers (same Welford order, so the
same bits) and reads the row once.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import cubin_library
from fastforks._core.patch import base_type, override

SIGNATURES = {f"torch_ln_j{j}_k{k}": "pppplif" for k in range(1, 9) for j in range(5)}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_ROWS = 4  # fixed: warps (rows) per 128-thread block


def supported(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None) -> bool:
    """Whether the custom kernel can normalize these tensors."""
    c = x.shape[-1] if x.ndim else 0
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and 0 < c <= 4096  # noqa: PLR2004 - 8 vectors of 4 per thread of 128
        and c % 4 == 0
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and all(
            t is not None and t.dtype == x.dtype and t.shape == (c,) and t.is_contiguous() and t.data_ptr() % 8 == 0
            for t in (weight, bias)
        )
    )


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """`F.layer_norm(x, (C,), weight, bias, eps)` for a `supported` fp16 `x` (same bits)."""
    vectors = x.shape[-1] // 4
    rows = x.numel() // x.shape[-1]
    y = torch.empty_like(x)
    if rows:
        k = -(-vectors // 128)
        # j > 0: every lane folds the same vectors (compile-time counts); needs C = 512 (k - 1) + 128 j
        j = (vectors - 128 * (k - 1)) // 32 if vectors % 32 == 0 and vectors > 128 * (k - 1) else 0
        grid = (-(-rows // _ROWS), 1, 1)
        load(x.device).launch(f"torch_ln_j{j}_k{k}", grid, (32 * _ROWS, 1, 1), x, weight, bias, y, rows, vectors, eps)
    return y


def reference(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
    """`F.layer_norm` over the last dim: what `norm` computes, for families whose card does not list this library."""
    return F.layer_norm(x, x.shape[-1:], weight, bias, eps)


@cache
def _eager_limit(device: torch.device) -> int:
    # On SM120, dispatching through ATen saves host time on small eager ViT grids.
    # Larger grids benefit from the single read, as do graphs with no per-op launch overhead.
    return 384 * 1024 if torch.cuda.get_device_capability(device) == (12, 0) else 0


def short_eager(x: torch.Tensor) -> bool:
    """Whether a short eager call should use native LayerNorm on this device."""
    return (
        x.is_cuda
        and x.numel() <= _eager_limit(x.device)
        and not torch.is_autocast_enabled()  # native LayerNorm can promote fp16 to fp32
        and not torch.cuda.is_current_stream_capturing()
    )


def norm(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Last-dimension LayerNorm. Use PyTorch directly for short eager inputs on measured devices."""
    if short_eager(x):
        return reference(x, weight, bias, eps)
    if supported(x, weight, bias):
        return layer_norm(x, cast("torch.Tensor", weight), cast("torch.Tensor", bias), eps)
    return reference(x, weight, bias, eps)


def _forward(mod: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """`nn.LayerNorm.forward` over the last dim through `norm`."""
    return norm(x, mod.weight, mod.bias, mod.eps)


GridNorm = Callable[[nn.LayerNorm, torch.Tensor], torch.Tensor]


def _dense_kernel(mod: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    return layer_norm(x, mod.weight, mod.bias, mod.eps)


def dense_native(mod: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """Apply plain LayerNorm to a token grid already selected for native execution."""
    return torch.layer_norm(x, mod.normalized_shape, mod.weight, mod.bias, mod.eps)


def dense_grid_forward(mod: nn.LayerNorm, x: torch.Tensor) -> GridNorm:
    """Choose one unbound forward for a homogeneous stack of plain affine LayerNorms.

    All layers must have the same dispatch, dtype, device and width. Inputs and parameters must stay
    contiguous and 8-byte aligned throughout. Read the actual weights each time, also for streamed blocks.
    """
    forward = type(mod).forward
    if forward is not _forward:
        return forward
    if short_eager(x):
        return dense_native
    return _dense_kernel if supported(x, mod.weight, mod.bias) else forward


def _plain(cls: type, mod: nn.Module) -> bool:
    """`nn.LayerNorm`, or timm's subclass without `_fast_norm` (its forward is then `F.layer_norm` alone)."""
    if cls is nn.LayerNorm:
        return True
    timm = f"{cls.__module__}.{cls.__qualname__}" == "timm.layers.norm.LayerNorm"
    return timm and not getattr(mod, "_fast_norm", True)


def patchable(mod: nn.Module) -> bool:
    """Whether the layer is an unmodified last-dimension LayerNorm."""
    return (
        _plain(base_type(mod), mod)
        and not hasattr(type(mod), "_fastforks_base")
        and len(cast("nn.LayerNorm", mod).normalized_shape) == 1
    )


def patch(root: object) -> int:
    """Route every plain last-dim `nn.LayerNorm` reachable from `root` through `norm` (same bits); their count.

    Walks modules, dicts, lists, tuples and the attributes of fastforks objects (a runner keeps its networks in any
    attribute). Other subclasses and modules whose forward is already overridden keep their own forward.
    """
    seen: set[int] = set()
    todo, count = [root], 0
    while todo:
        obj = todo.pop()
        if id(obj) in seen or isinstance(obj, (torch.Tensor, type)):
            continue
        seen.add(id(obj))
        if isinstance(obj, nn.Module):
            for mod in obj.modules():
                seen.add(id(mod))
                if patchable(mod):
                    override(mod, _forward)
                    count += 1
                if getattr(mod, "_ln2_w", None) is not None:  # folded norm2 of a fused ViT block
                    mod.__dict__["_ln_norm"] = norm
                    count += 1
        elif isinstance(obj, dict):
            todo.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            todo.extend(obj)
        elif type(obj).__module__.startswith("fastforks.") and hasattr(obj, "__dict__"):
            todo.extend(vars(obj).values())
    return count
