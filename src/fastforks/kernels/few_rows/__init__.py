"""Large linear layers on a few float32 rows (camera heads: one token per view) with fp16 weights.

Such a product takes the time to read its weights: fp16 halves it and the memory. Rows and sums stay fp32.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import cubin_library
from fastforks._core.patch import is_base, override

SIGNATURES = {"few_rows": "ppppiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_ROWS = 32  # of a launch
_WARPS = 4  # output columns per block
_LARGE = 1 << 20  # weights


def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """`F.linear(x, w.float(), b)` for float32 `x`, fp16 `w` `[N, K]` and float32 `b`, K a multiple of 8."""
    n, k = w.shape
    if x.dtype is not torch.float32 or w.dtype is not torch.float16 or k % 8 or not w.is_contiguous():
        msg = "Expected float32 rows and fp16 weights [N, 8 i]"
        raise ValueError(msg)
    if w.data_ptr() % 16 or (b is not None and (b.dtype is not torch.float32 or not b.is_contiguous())):
        msg = "Expected 16-byte aligned weights and a float32 bias"
        raise ValueError(msg)
    if x.numel() > _ROWS * k:  # cuBLAS's GEMM, faster from about 35 rows on, its fp32 copy of the weights included
        return F.linear(x, w.float(), b)
    rows = x.reshape(-1, k).contiguous()
    if rows.data_ptr() % 16:
        rows = rows.clone()
    y = x.new_empty((*x.shape[:-1], n))
    if y.numel():
        args = rows, w, b, y, len(rows), k, n
        load(x.device).launch("few_rows", (-(-n // _WARPS), 1, 1), (32 * _WARPS, 1, 1), *args)
    return y


def _forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return linear(x, self.weight, self.bias)


def halve(net: nn.Module) -> None:
    """Store the weights of the large `nn.Linear`s of a float32 `net` in fp16 and run them here."""
    for m in net.modules():
        if is_base(m, nn.Linear) and m.weight.numel() >= _LARGE and m.in_features % 8 == 0:
            m.weight.data = m.weight.data.half()
            override(m, _forward)
