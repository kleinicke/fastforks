"""ZoeDepth's inverse attractor update in one pass (`attract.cu`).

`attract`: every attractor of a pixel against every bin, float32 in PyTorch's order (sub, addcmul, addcdiv, add); the
torch loop takes three full `[N, bins, h, w]` passes per attractor.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.kernels import cubin_library, linear

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernel in attract.cu)
SIGNATURES = {"attract": "pppiilfl"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
MAX_ATTRACTORS = 16  # fixed: the kernel's register array


def attract(a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor | None:
    """`b + scale * sum_i (a_i - b) / (1 + 300 (a_i - b)^2)` for `a` `[N, A, h, w]`, `b` `[N, bins, h, w]` float32.

    None if unavailable or the inputs don't fit the kernel (not float32 CUDA, other shapes, more than 16 attractors).
    """
    n, attractors, h, w = a.shape
    if (
        a.dtype != torch.float32 or b.dtype != torch.float32 or not a.is_cuda or b.shape[0] != n
        or b.shape[2:] != a.shape[2:] or not 0 < attractors <= MAX_ATTRACTORS
    ):  # fmt: skip
        return None
    try:
        lib = load(a.device)
    except KernelUnavailableError:
        return None
    a, b = a.contiguous(), b.contiguous()
    out = torch.empty_like(b)
    count = n * h * w
    if count:
        lib.launch("attract", *linear(count), a, b, out, attractors, b.shape[1], h * w, scale, count)
    return out
