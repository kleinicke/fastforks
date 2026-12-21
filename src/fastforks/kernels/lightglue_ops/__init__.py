"""The elementwise steps of LightGlue's packed float16 matcher in one pass each, in the bits of the PyTorch ops.

`fastforks.shared.lightglue.batched` with float16 GEMM operands: per layer, the PyTorch ops read and write the token
buffers about 25 times around the 8 GEMMs and 2 attention calls (a copy, a stack and five elementwise kernels for the
rotary encoding; LayerNorm, GELU and a cast in each FFN; the residual add and its float16 copy). Here:
- `qkv_rope`: the self-attention's split of the interleaved Wqkv output and the rotary encoding of q and k;
- `ln_gelu`: the FFN's LayerNorm, GELU and cast to the float16 operand of its second GEMM;
- `residual`: the residual add and the float16 copy the next GEMMs read;
- `adapt`, `compact`: the early stop and pruning after a layer (the decisions' counts per segment, then the kept tokens
  gathered to their new rows), about 25 small PyTorch ops;
- `assign`: the assignment head after its two log-softmaxes (`fastforks.shared.lightglue.assignment.buffered` and
  upstream's `filter_matches`, about 20 ops) in three passes.

Each takes its GEMM's float32 product without the bias and adds the bias first: `mm(out_dtype=float32)` costs ~17 us of
host time per call, `addmm` with the bias ~33 us. With a float32 output, `acc + bias` rounds once either way.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "qkv_rope64_f32": "pppppppli",
    "ln_gelu512_f32": "ppppplf",
    "residual_shadow_f32": "ppppli",
    "adapt_counts": "pppppffi",
    "compact256_f32": "pppppppppppp",
    "assign_tiles": "ppppppppii",
    "assign_cols": "pppii",
    "assign_rows": "ppppppiif",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64
WIDTH = 512  # the FFN's hidden width (2 x the descriptor dim 256)
CHUNK = 256  # tokens per block of `adapt` and `compact`


def _ok(*tensors: torch.Tensor, dtype: torch.dtype = torch.float32, align: int = 16) -> bool:
    return all(t.dtype == dtype and t.is_cuda and t.is_contiguous() and t.data_ptr() % align == 0 for t in tensors)


def qkv_rope(
    qkv: torch.Tensor, bias: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wqkv's product `[T, heads * 192]` (per head `(64, 3)` interleaved) and bias, cos / sin `[T, 64]` -> q, k, v.

    float16 `[T, heads, 64]`: with `t = qkv + bias`, `(t * cos + rotate_half(t) * sin).half()` for q and k and
    `v.half()`, in the bits of these float32 PyTorch ops.
    """
    t, c = qkv.shape[0], heads * 3 * HEAD_DIM
    if (
        qkv.shape != (t, c)
        or bias.shape != (c,)
        or not _ok(qkv, bias, cos, sin)
        or {cos.numel(), sin.numel()} != {t * HEAD_DIM}
    ):
        msg = "lightglue_ops.qkv_rope: contiguous 16-byte aligned float32 [T, heads * 192] qkv, bias, [T, 64] cos, sin"
        raise ValueError(msg)
    q, k, v = (qkv.new_empty(t, heads, HEAD_DIM, dtype=torch.float16) for _ in range(3))
    rows = t * heads
    if rows:
        load(qkv.device).launch(
            "qkv_rope64_f32", (-(-rows // 8), 1, 1), (128, 1, 1), qkv, bias, cos, sin, q, k, v, rows, heads
        )
    return q, k, v


def ln_gelu(
    h: torch.Tensor, h_bias: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    """`F.gelu(F.layer_norm(h + h_bias, (512,), weight, bias, eps)).half()` for float32 `[T, 512]` (same bits)."""
    if h.ndim != 2 or h.shape[1] != WIDTH or not _ok(h, h_bias, weight, bias):  # noqa: PLR2004 - rows
        msg = "lightglue_ops.ln_gelu: contiguous 16-byte aligned float32 [T, 512] input and [512] biases and weights"
        raise ValueError(msg)
    if {h_bias.shape, weight.shape, bias.shape} != {(WIDTH,)}:
        msg = "lightglue_ops.ln_gelu: [512] biases and weights"
        raise ValueError(msg)
    y = h.new_empty(h.shape, dtype=torch.float16)
    if h.shape[0]:
        load(h.device).launch(
            "ln_gelu512_f32", (-(-h.shape[0] // 4), 1, 1), (128, 1, 1), h, h_bias, weight, bias, y, h.shape[0], eps
        )
    return y


def residual(x: torch.Tensor, y: torch.Tensor, y_bias: torch.Tensor, shadow: torch.Tensor) -> None:
    """`x += y + y_bias; shadow[:, :C] = x.half()`: float32 `[T, C]` x, y, `[C]` y_bias, float16 `[T, 2 C]` shadow.

    The bits of these PyTorch ops.
    """
    t, c = x.shape
    if (
        y.shape != x.shape
        or y_bias.shape != (c,)
        or shadow.shape != (t, 2 * c)
        or c % 4
        or not _ok(x, y, y_bias)
        or not _ok(shadow, dtype=torch.float16)
    ):
        msg = (
            "lightglue_ops.residual: contiguous 16-byte aligned float32 [T, C] x, y, [C] bias, float16 [T, 2 C] shadow"
        )
        raise ValueError(msg)
    n = t * c // 4
    if n:
        load(x.device).launch("residual_shadow_f32", (-(-n // 256), 1, 1), (256, 1, 1), x, y, y_bias, shadow, t, c // 4)


def adapt(  # noqa: PLR0913, PLR0917 - the kernel's own arguments
    logits: torch.Tensor,
    cu: torch.Tensor,
    prune: torch.Tensor,
    chunks: int,
    threshold: float,
    min_match: float,
    *,
    early: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Early stop and pruning after a layer per segment `[cu[s], cu[s + 1])`, in `chunks` chunks of 256 tokens.

    `logits` float32 `[T, 2]`: token confidence and matchability before their sigmoid; `cu` int32 `[S + 1]`; `prune`
    int32 `[S]`: whether the segment is pruned. Returns `keep` uint8 `[T]` (`not prune or sigmoid(m) > min_match or
    (early and sigmoid(c) <= threshold)`) and int32 `[S, chunks, 2]` counts per chunk: tokens with `sigmoid(c) <
    threshold`, kept tokens. The bits of these float32 PyTorch ops.
    """
    s = prune.shape[0]
    if (
        logits.ndim != 2  # noqa: PLR2004 - [T, 2]
        or logits.shape[1] != 2  # noqa: PLR2004
        or cu.shape != (s + 1,)
        or not _ok(logits)
        or not _ok(cu, prune, dtype=torch.int32, align=4)
    ):
        msg = "lightglue_ops.adapt: contiguous float32 [T, 2] logits, int32 [S + 1] cu and [S] prune on the GPU"
        raise ValueError(msg)
    keep = logits.new_empty(logits.shape[0], dtype=torch.uint8)
    counts = logits.new_empty(s, chunks, 2, dtype=torch.int32)
    if s and chunks:
        load(logits.device).launch(
            "adapt_counts", (chunks, s, 1), (CHUNK, 1, 1), logits, cu, prune, keep, counts, threshold, min_match, early
        )
    return keep, counts


def compact(  # noqa: PLR0913, PLR0917 - the kernel's own arguments
    keep: torch.Tensor,
    cu: torch.Tensor,
    dst: torch.Tensor,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ind: torch.Tensor,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The tokens in `keep` (uint8 `[T]`) of `adapt`'s chunks, in order, to `rows` new rows.

    `cu` int32 `[S + 1]` segment starts; `dst` int32 `[S, chunks]`: the new row of each chunk's first kept token, -1
    for a dropped segment. Returns float32 `x2` `[rows, 256]`, its float16 copy in the first 256 columns of `shadow2`
    `[rows, 512]` (the rest unset), and the kept rows of `cos`, `sin` (float32 `[T, 1, 64]`) and `ind` (int64 `[T]`).
    """
    t, s = keep.shape[0], cu.shape[0] - 1
    if (
        x.shape != (t, WIDTH // 2)
        or {cos.shape, sin.shape} != {(t, 1, HEAD_DIM)}
        or ind.shape != (t,)
        or dst.ndim != 2  # noqa: PLR2004 - [S, chunks]
        or dst.shape[0] != s
        or not _ok(x, cos, sin)
        or not _ok(keep, dtype=torch.uint8, align=1)
        or not _ok(cu, dst, dtype=torch.int32, align=4)
        or not _ok(ind, dtype=torch.int64)
    ):
        msg = (
            "lightglue_ops.compact: contiguous uint8 [T] keep, int32 [S + 1] cu, [S, chunks] dst, float32 [T, 256] x,"
            " [T, 1, 64] cos, sin, int64 [T] ind on the GPU"
        )
        raise ValueError(msg)
    out = (
        x.new_empty(rows, WIDTH // 2),
        x.new_empty(rows, WIDTH, dtype=torch.float16),
        cos.new_empty(rows, 1, HEAD_DIM),
        sin.new_empty(rows, 1, HEAD_DIM),
        ind.new_empty(rows),
    )
    if rows and s and dst.shape[1]:
        load(x.device).launch(
            "compact256_f32", (dst.shape[1], s, 1), (CHUNK, 1, 1), keep, cu, dst, x, cos, sin, ind, *out
        )
    return out


def assign(
    rows: torch.Tensor, cols: torch.Tensor, z0: torch.Tensor, z1: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LightGlue's match filter of side 0 on the scores `(z0[i] + z1[j]) + (rows[i, j] + cols[j, i])`.

    `rows` `[M, N]` and `cols` `[N, M]` float32: the row and column log-softmaxes of the similarity; `z0` `[M]`, `z1`
    `[N]`: the log-sigmoids of the matchabilities (`assignment.buffered`'s score rectangle). Returns `m0` int64 `[M]`
    (each row's first argmax), `score` float32 `[M]` (`exp` of the row maximum if the argmax is mutual, else 0) and
    `valid` bool `[M]` (mutual and `score > threshold`): upstream's `filter_matches` for side 0, in the bits of the
    PyTorch ops.
    """
    m, n = rows.shape if rows.ndim == 2 else (0, 0)  # noqa: PLR2004 - matrix
    if (
        not m
        or not n
        or cols.shape != (n, m)
        or z0.shape != (m,)
        or z1.shape != (n,)
        or not _ok(rows, cols, z0, z1, align=4)
    ):
        msg = "lightglue_ops.assign: contiguous float32 [M, N] rows, [N, M] cols, [M] z0, [N] z1 on the GPU (M, N > 0)"
        raise ValueError(msg)
    gx, gy = -(-n // 32), -(-m // 32)
    row_val, col_val = rows.new_empty(m, gx), rows.new_empty(gy, n)
    row_idx, col_idx, m1 = (rows.new_empty(shape, dtype=torch.int32) for shape in ((m, gx), (gy, n), (n,)))
    m0 = rows.new_empty(m, dtype=torch.int64)
    score = rows.new_empty(m)
    valid = rows.new_empty(m, dtype=torch.bool)
    lib = load(rows.device)
    lib.launch("assign_tiles", (gx, gy, 1), (32, 8, 1), rows, cols, z0, z1, row_val, row_idx, col_val, col_idx, m, n)
    lib.launch("assign_cols", (-(-n // 256), 1, 1), (256, 1, 1), col_val, col_idx, m1, gy, n)
    lib.launch(
        "assign_rows", (-(-m // 256), 1, 1), (256, 1, 1), row_val, row_idx, m1, m0, score, valid, gx, m, threshold
    )
    return m0, score, valid
