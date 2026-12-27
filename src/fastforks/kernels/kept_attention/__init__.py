"""One softmax attention over several sets of values, its weights kept in 16 or 8 bits (`kept_attention.cu`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import torch

from fastforks._core.kernels import cubin_library

WIDTH = 128  # columns of the queries, keys and values
SIGNATURES = dict.fromkeys(("keep8", "keep16"), "ppppiiif") | dict.fromkeys(
    ("readout8", "readout16"), "p" * 6 + "i" * 5
)
_AMD_SIGNATURES = SIGNATURES | {"columns": "ppi"}  # `kept_attention.hip.cu`
load = cubin_library(Path(__file__).with_name("manifest.toml"), _AMD_SIGNATURES if torch.version.hip else SIGNATURES)


class Weights(NamedTuple):
    """`softmax(scale q k^T)` of the first `rows` queries."""

    kept: torch.Tensor  # uint8 or float16, in the kernels' order
    inverse: torch.Tensor  # [B, rows], float32
    rows: int
    keys: int


def _need(what: str, t: torch.Tensor, rows: int, batch: int) -> None:
    if t.shape != (batch, rows, WIDTH) or t.dtype != torch.float16 or t.stride(2) != 1 or t.stride(1) % 8:
        msg = f"kept_attention: {what} must be float16 {(batch, rows, WIDTH)}, got {tuple(t.shape)} {t.dtype}"
        raise ValueError(msg)
    if not t.is_cuda or t.data_ptr() % 16 or (batch > 1 and t.stride(0) != rows * t.stride(1)):
        msg = f"kept_attention: {what} must be packed, but for its rows, at a 16-byte address on CUDA"
        raise ValueError(msg)


def keep(q: torch.Tensor, k: torch.Tensor, scale: float, most_bytes: int) -> Weights:
    """The weights of `q` `[B, N, 128]` over `k` `[B, M, 128]` (float16), of as many queries as `most_bytes` hold.

    In 16 bits if those of all queries fit, else in 8.
    """
    (b, n, _), m = q.shape, k.shape[1]
    q, k = q.contiguous(), k.contiguous()
    _need("q", q, n, b)
    _need("k", k, m, b)
    keys = m + -m % 64
    most = most_bytes // (b * keys) // 16 * 16  # rows of bytes
    dtype, rows = (torch.float16, n) if 2 * (n + -n % 16) <= most else (torch.uint8, min(n, most))
    kept = torch.empty((b, rows + -rows % 16, keys), dtype=dtype, device=q.device)
    out = Weights(kept, torch.empty((b, rows), device=q.device), rows, m)
    if kept.numel():
        args = q, k, *out[:2], n, rows, m, scale * math.log2(math.e)
        block = 128 if torch.version.hip else 64
        load(q.device).launch(f"keep{8 * dtype.itemsize}", (-(-rows // block), b, 1), (128, 1, 1), *args)
    return out


def readout(
    weights: Weights, v: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """`base + gamma * weights @ v` into the first rows of `out`; float16 `[B, N, 128]`, the last two maybe slices."""
    (b, n, _), (_, inverse, rows, m) = out.shape, weights
    _need("v", v := v.contiguous(), m, b)
    _need("base", base, n, b)
    _need("out", out, n, b)
    if gamma.shape != (1,) or gamma.dtype != torch.float16 or inverse.shape != (b, rows) or rows > n:
        msg = f"kept_attention: gamma {tuple(gamma.shape)} {gamma.dtype}, {rows} rows of weights for {n}"
        raise ValueError(msg)
    if rows:
        kernel, block = ("readout16", 64) if weights.kept.dtype == torch.float16 else ("readout8", 128)
        if torch.version.hip:
            block, tiles, given = 128, -(-m // 16), v
            v = torch.empty((b, tiles, WIDTH, 16), dtype=torch.float16, device=v.device)
            load(v.device).launch("columns", (tiles, b, 1), (128, 1, 1), given, v, m)
        args = weights.kept, inverse, v, base, gamma, out, n, rows, m, base.stride(1), out.stride(1)
        load(v.device).launch(kernel, (-(-rows // block), b, 1), (128, 1, 1), *args)
    return out
