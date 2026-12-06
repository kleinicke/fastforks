"""fp16 LayerNorm over the last dim, bit-equal to `F.layer_norm` (PyTorch's vectorized CUDA kernel) in one warp a row.

PyTorch's kernel runs one 128-thread block a row and reads the row twice: [5184, 1024] 37 us on an RTX 5060 Ti, three
times a copy of the same tensor. Here one warp plays the block's four warps in registers (same Welford order, so the
same bits) and reads the row once.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library

SIGNATURES = {f"torch_ln_j{j}_k{k}": "pppplif" for k in range(1, 9) for j in range(5)}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_ROWS = 4  # fixed: warps (rows) per 128-thread block


def supported(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None) -> bool:
    """Whether `layer_norm(x, weight, bias)` takes this kernel (else PyTorch's)."""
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


def norm(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
    """`F.layer_norm` over the last dim: this kernel when `supported`, else PyTorch's (same bits either way)."""
    if supported(x, weight, bias):
        return layer_norm(x, cast("torch.Tensor", weight), cast("torch.Tensor", bias), eps)
    return F.layer_norm(x, x.shape[-1:], weight, bias, eps)
