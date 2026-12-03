"""Flash attention forward (head dim 64) with fp16-accumulate tensor-core products."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library

SIGNATURES = {"flash64_m1": "pppp" + "l" * 12 + "iif", "flash64_m2": "pppp" + "l" * 12 + "iif"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64
_ROWS = 64  # query rows per block and m16 tile (4 warps)


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, tiles: int = 2, scale_dim: int = HEAD_DIM
) -> torch.Tensor:
    """`softmax(q k^T / sqrt(d)) v` for fp16 `[B, H, N, d]` tensors (any batch/head/token strides, d contiguous).

    d = 64, or a multiple of 8 below it (zero-padded to 64).
    Returns a new `[B, H, Nq, d]` tensor laid out `[B, Nq, H, d]` in memory (a transposed view), as the caller's
    `[B, Nq, H * d]` output projection wants.
    """
    b, h, nq, d = q.shape
    nk = k.shape[2]
    if d < HEAD_DIM and d % 8 == 0 and d > 0:  # zero columns change neither the scores nor the used output columns
        pad = (0, HEAD_DIM - d)
        q, k, v = (F.pad(t, pad) for t in (q, k, v))
        return attention(q, k, v, tiles=tiles, scale_dim=d)[..., :d]
    if (
        d != HEAD_DIM
        or k.shape != (b, h, nk, d)
        or v.shape != (b, h, nk, d)
        or any(t.dtype != torch.float16 or t.stride(-1) != 1 or t.data_ptr() % 16 for t in (q, k, v))
        or any(t.stride(i) % 8 for t in (q, k, v) for i in range(3))
    ):
        msg = "Expected fp16 [B, H, N, 64] tensors with unit head-dim stride and 16-byte aligned rows"
        raise ValueError(msg)
    out = q.new_empty((b, nq, h, d)).transpose(1, 2)
    strides = [*q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3]]
    block_rows = 4 * 16 * tiles
    grid = (-(-nq // block_rows), h, b)
    load(q.device).launch(
        f"flash64_m{tiles}", grid, (128, 1, 1), q, k, v, out, *strides, nq, nk, math.log2(math.e) / math.sqrt(scale_dim)
    )
    return out
