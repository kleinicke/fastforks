"""Flash attention forward (head dims 40, 56, 64, 72, 80, 96) with fp16-accumulate tensor-core products.

P V always accumulates in fp16 (P <= 1). The scores Q K^T accumulate in fp32 by default; `fp16_scores=True` takes the
faster fp16-accumulate kernel, only for callers whose raw scores |q.k| stay far below the fp16 range (SD2.1 UNets reach
3e5: inf/NaN in fp16).
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library

NATIVE_DIMS = (64, 40, 80, 72, 96, 56)  # head dims with own kernels; other multiples of 8 below 64 are padded to 64
SIGNATURES = {f"flash{d}{s}_m{m}": "pppp" + "l" * 12 + "iif" for d in NATIVE_DIMS for s in ("", "s") for m in (1, 2)}
SIGNATURES.update({f"flash64{s}_rp_m{m}": "pppppp" + "l" * 18 + "iifi" for s in ("", "s") for m in (1, 2)})
SIGNATURES["flash64s_table_m2"] = "ppppp" + "l" * 13 + "iifi"
SIGNATURES.update({f"varlen64{s}_m{m}": "ppppppp" + "l" * 8 + "f" for s in ("", "s") for m in (1, 2)})
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64
_ROWS = 64  # query rows per block and m16 tile (4 warps)
_LOG2E_8 = math.log2(math.e) / math.sqrt(HEAD_DIM)  # the 64-dim kernels' exp2 score scale


def attention(  # noqa: PLR0913 - the kernel options
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tiles: int = 2,
    scale_dim: int | None = None,
    fp16_scores: bool = False,
) -> torch.Tensor:
    """`softmax(q k^T / sqrt(d)) v` for fp16 `[B, H, N, d]` tensors (any batch/head/token strides, d contiguous).

    d = 40, 56, 64, 72, 80 or 96, or another multiple of 8 below 64 (zero-padded to 64).
    Returns a new `[B, H, Nq, d]` tensor laid out `[B, Nq, H, d]` in memory (a transposed view), as the caller's
    `[B, Nq, H * d]` output projection wants.
    """
    b, h, nq, d = q.shape
    nk = k.shape[2]
    if d not in NATIVE_DIMS and 0 < d < HEAD_DIM and d % 8 == 0:  # zero columns change no score or used output
        pad = (0, HEAD_DIM - d)
        q, k, v = (F.pad(t, pad) for t in (q, k, v))
        return attention(q, k, v, tiles=tiles, scale_dim=d, fp16_scores=fp16_scores)[..., :d]
    if (
        d not in NATIVE_DIMS
        or k.shape != (b, h, nk, d)
        or v.shape != (b, h, nk, d)
        or any(t.dtype != torch.float16 or t.stride(-1) != 1 or t.data_ptr() % 16 for t in (q, k, v))
        or any(t.stride(i) % 8 for t in (q, k, v) for i in range(3))
    ):
        msg = f"Expected fp16 [B, H, N, d] tensors, d in {NATIVE_DIMS}, unit head-dim stride and 16-byte aligned rows"
        raise ValueError(msg)
    out = q.new_empty((b, nq, h, d)).transpose(1, 2)
    strides = [*q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3]]
    block_rows = 4 * 16 * tiles
    grid = (-(-nq // block_rows), h, b)
    load(q.device).launch(
        f"flash{d}{'' if fp16_scores else 's'}_m{tiles}",
        grid,
        (128, 1, 1),
        q,
        k,
        v,
        out,
        *strides,
        nq,
        nk,
        math.log2(math.e) / math.sqrt(scale_dim or d),
    )
    return out


def attention_rp(  # noqa: PLR0913, PLR0917
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    kw: int,
    *,
    tiles: int = 2,
    fp16_scores: bool = False,
) -> torch.Tensor:
    """`softmax(q k^T / sqrt(d) + rel_h[:, :, :, key // kw] + rel_w[:, :, :, key % kw]) v`, d = 64.

    `rel_h` / `rel_w` are fp16 `[B, H, Nq, table width]` (the decomposed relative-position terms, unscaled),
    key `j` sits at row `j // kw`, column `j % kw` of the key grid; `kw` and the width of `rel_w` are even.
    Returns the layout of `attention`.
    """
    b, h, nq, d = q.shape
    nk = k.shape[2]
    if (
        d != HEAD_DIM
        or kw % 2
        or rel_w.shape[-1] % 2
        or rel_h.shape[:3] != (b, h, nq)
        or rel_w.shape[:3] != (b, h, nq)
        or k.shape != (b, h, nk, d)
        or v.shape != (b, h, nk, d)
        or any(t.dtype != torch.float16 or t.stride(-1) != 1 or t.data_ptr() % 16 for t in (q, k, v))
        or any(t.stride(i) % 8 for t in (q, k, v) for i in range(3))
        or any(t.dtype != torch.float16 or t.stride(-1) != 1 or t.data_ptr() % 4 for t in (rel_h, rel_w))
        or rel_w.stride(2) % 2
        or any(s % 2 for s in rel_w.stride()[:2])
    ):
        msg = (
            "Expected fp16 [B, H, N, 64] q/k/v and fp16 [B, H, Nq, width] relative-position tables with even key width"
        )
        raise ValueError(msg)
    out = q.new_empty((b, nq, h, d)).transpose(1, 2)
    strides = [
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        *out.stride()[:3],
        *rel_h.stride()[:3],
        *rel_w.stride()[:3],
    ]
    grid = (-(-nq // (4 * 16 * tiles)), h, b)
    load(q.device).launch(
        f"flash64{'' if fp16_scores else 's'}_rp_m{tiles}",
        grid,
        (128, 1, 1),
        q,
        k,
        v,
        out,
        rel_h,
        rel_w,
        *strides,
        nq,
        nk,
        math.log2(math.e) / math.sqrt(HEAD_DIM),
        kw,
    )
    return out


def attention_table(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, table: torch.Tensor, grid_w: int
) -> torch.Tensor:
    """`softmax(q k^T / 8 + bias) v` for a class token and a `grid_h x grid_w` grid of tokens (BEiT), d = 64.

    `table` is the fp16 `[H, (2 grid_h - 1) * (2 grid_w - 1) + 3]` relative position bias per head: the grid offsets
    query - key (rows, then columns, from the most negative), then class -> any, any -> class and class -> class. The
    kernel looks each entry up, so the `[H, N, N]` bias is never formed. Scores accumulate in fp32. Returns the layout
    of `attention`.
    """
    b, h, n, d = q.shape
    grid_h = (n - 1) // grid_w
    if (
        d != HEAD_DIM
        or n != grid_h * grid_w + 1
        or k.shape != q.shape
        or v.shape != q.shape
        or any(t.dtype != torch.float16 or t.stride(-1) != 1 or t.data_ptr() % 16 for t in (q, k, v))
        or any(t.stride(i) % 8 for t in (q, k, v) for i in range(3))
        or table.shape != (h, (2 * grid_h - 1) * (2 * grid_w - 1) + 3)
        or table.dtype != torch.float16
        or table.stride(-1) != 1
        or table.device != q.device
    ):
        msg = "Expected fp16 [B, H, 1 + grid_h * grid_w, 64] q/k/v and an fp16 [H, entries] bias table of that grid"
        raise ValueError(msg)
    out = q.new_empty((b, n, h, d)).transpose(1, 2)
    strides = [*q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3], table.stride(0)]
    grid = (-(-n // (2 * _ROWS)), h, b)
    load(q.device).launch("flash64s_table_m2", grid, (128, 1, 1), q, k, v, out, table, *strides, n, n, _LOG2E_8, grid_w)
    return out


def varlen(  # noqa: PLR0913, PLR0917 - the packed layout and the kernel options
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu: torch.Tensor,
    kstart: torch.Tensor,
    klen: torch.Tensor,
    max_len: int,
    *,
    tiles: int = 1,
    fp16_scores: bool = False,
) -> torch.Tensor:
    """`softmax(q k^T / 8) v` per packed segment of token-major fp16 `[T, H, 64]` tensors.

    Segment `s` has its queries at rows `cu[s] ... cu[s + 1] - 1` of `q` and its keys / values at rows
    `kstart[s] ... kstart[s] + klen[s] - 1` of `k` / `v` (int32 device tensors; `max_len` >= every segment's query
    count). Any row and head strides (head dim contiguous, 16-byte aligned rows). Returns a new contiguous `[T, H, 64]`
    tensor; rows outside the segments and segments without keys are not written.
    """
    t, h, d = q.shape
    s = kstart.shape[0]
    qs, ks, vs = q.stride(), k.stride(), v.stride()
    # called per layer by packed matchers: plain comparisons, no generators (half the host time)
    if (
        d != HEAD_DIM
        or k.shape[1:] != (h, d)
        or v.shape[1:] != (h, d)
        or not q.dtype == k.dtype == v.dtype == torch.float16
        or (qs[2], ks[2], vs[2]) != (1, 1, 1)
        or (q.data_ptr() | k.data_ptr() | v.data_ptr()) % 16
        or (qs[0] | qs[1] | ks[0] | ks[1] | vs[0] | vs[1]) % 8
        or cu.shape != (s + 1,)
        or klen.shape != (s,)
        or not cu.dtype == kstart.dtype == klen.dtype == torch.int32
        or not (cu.is_contiguous() and kstart.is_contiguous() and klen.is_contiguous())
    ):
        msg = "flash_hacc.varlen: fp16 [T, H, 64] q, k, v (unit head-dim stride, 16-byte rows), int32 [S + 1] cu, [S]"
        raise ValueError(msg + " kstart, klen")
    out = q.new_empty((t, h, d))
    if s and max_len:
        strides = (qs[1], qs[0], ks[1], ks[0], vs[1], vs[0], d, h * d)  # head, row strides; out is contiguous
        load(q.device).launch(
            f"varlen64{'' if fp16_scores else 's'}_m{tiles}",
            (-(-max_len // (_ROWS * tiles)), h, s),
            (128, 1, 1),
            q,
            k,
            v,
            out,
            cu,
            kstart,
            klen,
            *strides,
            _LOG2E_8,
        )
    return out
