"""Stereo test tail in one kernel (`regress.cu`): trilinear upsampling of the cost, softmax over disparity, regression.

`upsample_soft_argmax(cost, depth, height, width, values)` equals `sum(softmax(F.interpolate(cost, [depth, height,
width], mode="trilinear"), 1) * values, 1)` (upstream PSMNet / GwcNet / Cas-GwcNet) without the full-resolution
volumes: each output pixel keeps its `d` bilinear values in shared memory.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.kernels import cubin_library, linear, shared_memory

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in regress.cu)
SIGNATURES = dict.fromkeys(("upsample_soft_argmax_half", "upsample_soft_argmax_float"), "pppiiiiiilllllllllfff")
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

_THREADS = 128  # fixed: pixels per block
_SMEM = 96 * 1024  # fixed: shared-memory cap per block


def upsample_soft_argmax(
    cost: torch.Tensor, depth: int, height: int, width: int, values: torch.Tensor | None = None
) -> torch.Tensor | None:
    """Disparity `[B, height, width]` float32 from `cost` `[B, 1, d, h, w]` (fp16 / fp32 CUDA, any strides).

    `values`: float32 disparities broadcastable to `[B, depth, height, width]` (any strides), else disparity = index.
    The sizes must be integer multiples of the volume's. None if the library is unavailable or `d` does not fit.
    """
    b, _, d, h, w = cost.shape
    if not cost.is_cuda or cost.dtype not in (torch.float16, torch.float32):
        return None
    limit = min(_SMEM, shared_memory(cost.device))
    threads = _THREADS if d * _THREADS * 4 <= limit else _THREADS // 2
    if d * threads * 4 > limit:
        return None
    try:
        lib = load(cost.device)
    except KernelUnavailableError:
        return None
    out = torch.empty((b, height, width), device=cost.device, dtype=torch.float32)
    total = out.numel()
    if total == 0:
        return out
    if values is not None:  # broadcast dims get stride 0
        values = values.expand(b, depth, height, width)
    sv = values.stride() if values is not None else (0, 0, 0, 0)
    kernel = "upsample_soft_argmax_half" if cost.dtype == torch.float16 else "upsample_soft_argmax_float"
    grid, block = linear(total, threads)
    lib.launch(
        kernel, grid, block, cost, values, out, d, h, w, depth, height, width, total,
        cost.stride(0), cost.stride(2), cost.stride(3), cost.stride(4), *sv,
        1.0 / (depth // d), 1.0 / (height // h), 1.0 / (width // w), smem=d * threads * 4,
    )  # fmt: skip
    return out
