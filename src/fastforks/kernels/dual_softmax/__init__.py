"""Dual-softmax matching in a single dense correlation matrix; LoFTR's attention in its fine windows."""

from collections.abc import Iterable
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "lse_parts": "pppii",
    "assign_maxima": "pppppppii",
    "window_attention": "pppp",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_STRIP = 2048  # rows of a similarity matrix at a time, a multiple of 128: smaller tables of the tiles' results


def matches(
    desc_a: torch.Tensor, desc_b: torch.Tensor, inv_temp: float, threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mutual maxima of the dual softmax of `inv_temp * desc_a desc_b^T` that exceed `threshold`.

    `desc_a` `[M, C]`, `desc_b` `[N, C]`: float16 or bfloat16 on CUDA, not empty. The similarity is one GEMM with
    float32 accumulation and output. LightGlue's assignment with all points matchable is the dual softmax.

    Returns:
        Per row of `desc_a` its match in `desc_b` or -1 `[M]`, and the probability of its mutual maximum (else 0) `[M]`.
    """
    zero = desc_a.new_zeros((), dtype=torch.float32)
    sim = torch.addmm(zero, desc_a, desc_b.mT, torch.float32, beta=0, alpha=inv_temp)
    sure = zero.new_zeros(max(sim.shape))
    cols, _, scores, _ = assignment_matches(sim, sure[: len(desc_a)], sure[: len(desc_b)], threshold)
    return cols, scores


def _combine(parts: torch.Tensor, dim: int) -> torch.Tensor:
    """Log-sum-exp from `(max, sum exp(x - max))` partials (`[..., 2]`) along `dim`."""
    m, s = parts.unbind(-1)
    top = m.amax(dim, keepdim=True)
    return (top + (s * (m - top).exp()).sum(dim, keepdim=True).log()).squeeze(dim)


def _row_lse(sim: torch.Tensor, col_parts: torch.Tensor) -> torch.Tensor:
    """Each row's log-sum-exp; the columns' partials go into `col_parts`."""
    rows, cols = sim.shape
    row_parts = sim.new_empty((rows, (cols + 31) // 32, 2))
    grid = (row_parts.shape[1], len(col_parts), 1)
    load(sim.device).launch("lse_parts", grid, (32, 8, 1), sim, row_parts, col_parts, rows, cols)
    return _combine(row_parts, 1)


def _argmax(val: torch.Tensor, idx: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The maximum of per-tile `(value, index)` partials along `dim` and its index."""
    best = val.max(dim, keepdim=True)
    return best.values.squeeze(dim), idx.gather(dim, best.indices).squeeze(dim).long()


def _maxima(
    strips: Iterable[torch.Tensor], a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per row the maximum of `2 sim - a` and its column, per column the row of the maximum of `2 sim - b`.

    `strips`: the rows of `sim`, `_STRIP` at a time.
    """
    rows, cols, r = len(b), len(a), 0
    gx, gy = (cols + 31) // 32, (rows + 127) // 128
    col_val, col_idx = a.new_empty((gy, cols)), a.new_empty((gy, cols), dtype=torch.int32)
    found = []
    for sim in strips:
        n = len(sim)
        col, idx = (t[r // 128 : (r + n + 127) // 128] for t in (col_val, col_idx))
        row_val, row_idx = a.new_empty((n, gx)), a.new_empty((n, gx), dtype=torch.int32)
        args = sim, a, b[r : r + n], row_val, row_idx, col, idx, n, cols
        load(sim.device).launch("assign_maxima", (gx, len(col), 1), (32, 8, 1), *args)
        found.append(_argmax(row_val, row_idx, 1))
        if r:
            idx += r
        r += n
        del sim, args  # before the next strip is made
    top0, m0 = found[0] if len(found) == 1 else (torch.cat(t) for t in zip(*found, strict=True))
    return top0, m0, _argmax(col_val, col_idx, 0)[1]


def mutual_maxima(desc_a: torch.Tensor, desc_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The pairs that have the largest product with each other: rows of `desc_a`, of `desc_b` (CUDA float32, not empty).

    Ties take the lower index.
    """
    zero = desc_a.new_zeros(max(len(desc_a), len(desc_b)))
    products = (a @ desc_b.mT for a in desc_a.split(_STRIP))
    _, m0, m1 = _maxima(products, zero[: len(desc_b)], zero[: len(desc_a)])
    rows = torch.where(m1[m0] == torch.arange(len(m0), device=m0.device))[0]
    return rows, m0[rows]


def assignment_matches(
    sim: torch.Tensor, lz0: torch.Tensor, lz1: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """LightGlue's `filter_matches(sigmoid_log_double_softmax(sim, z0, z1), threshold)` for one pair, in two passes.

    `sim` `[M, N]` float32 (contiguous, CUDA), `lz0` `[M]` / `lz1` `[N]` the log-sigmoids of the matchabilities. The
    log-assignment `2 sim - lse0[i] - lse1[j] + lz0[i] + lz1[j]` is not formed: its row argmax is that of
    `2 sim - lse1 + lz1`, its column argmax that of `2 sim - lse0 + lz0`. Equal up to float rounding (the row and
    column log-sum-exps are online sums; ties take the lower index).

    Returns:
        `m0` `[M]`, `m1` `[N]` (match index or -1), `mscores0` `[M]`, `mscores1` `[N]`.

    Raises:
        ValueError: `sim` is not a contiguous CUDA float32 matrix, or the shapes differ.
    """
    rows, cols = sim.shape if sim.ndim == 2 else (0, 0)  # noqa: PLR2004 - matrix
    if (
        sim.ndim != 2  # noqa: PLR2004 - matrix
        or sim.dtype != torch.float32
        or not sim.is_cuda
        or not sim.is_contiguous()
        or not rows
        or not cols
        or lz0.shape != (rows,)
        or lz1.shape != (cols,)
    ):
        msg = f"assignment_matches: unsupported sim {tuple(sim.shape)}, lz0 {tuple(lz0.shape)}, lz1 {tuple(lz1.shape)}"
        raise ValueError(msg)
    strips, col_parts = sim.split(_STRIP), sim.new_empty(((rows + 127) // 128, cols, 2))
    lse0 = torch.cat([_row_lse(*s) for s in zip(strips, col_parts.split(_STRIP // 128), strict=True)])
    a = (_combine(col_parts, 0) - lz1.float()).contiguous()
    b = (lse0 - lz0.float()).contiguous()
    del col_parts
    top0, m0, m1 = _maxima(strips, a, b)
    # upstream `filter_matches` from here
    mutual0 = torch.arange(rows, device=sim.device) == m1.gather(0, m0)
    mutual1 = torch.arange(cols, device=sim.device) == m0.gather(0, m1)
    zero = sim.new_zeros(())
    mscores0 = torch.where(mutual0, (top0 - b).exp(), zero)
    mscores1 = torch.where(mutual1, mscores0.gather(0, m1), zero)
    valid0 = mutual0 & (mscores0 > threshold)
    valid1 = mutual1 & valid0.gather(0, m1)
    return torch.where(valid0, m0, -1), torch.where(valid1, m1, -1), mscores0, mscores1


def window_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """LoFTR's linear attention, 8 heads of 16, of fp16 `[N, 25, 128]` windows."""
    if any(t.shape != (len(q), 25, 128) or t.dtype != torch.float16 or not t.is_contiguous() for t in (q, k, v)):
        msg = "Expected contiguous fp16 [N, 25, 128] windows"
        raise ValueError(msg)
    out = torch.empty_like(q)
    if len(q):
        load(q.device).launch("window_attention", (len(q), 1, 1), (128, 1, 1), q, k, v, out)
    return out
