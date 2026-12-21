"""fp16 LayerNorm of 64-wide head rows, bit-equal to `F.layer_norm`, alone or fused with LightGlue's pairwise rotary.

FlexGlue's self-attention splits the `(H, 64, 3)`-interleaved Wqkv output, LayerNorms q and k per head and rotates
pairs `(x1, x2) -> (x1 c - x2 s, x2 c + x1 s)` in float16 PyTorch ops: a copy, a one-warp-a-row LayerNorm with half
its lanes idle and five elementwise kernels per q / k. Here a half-warp reads one head's 192 interleaved values once
and writes contiguous q, k, v with the same bits.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"qkv_ln_rope64": "ppppppppplif", "ln64": "pppplf"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64
_ROWS = 8  # half-warps (rows) per 128-thread block


def _ok(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.float16 and t.is_cuda and t.is_contiguous() and t.data_ptr() % 8 == 0 for t in tensors)


def _grid(rows: int) -> tuple[int, int, int]:
    return (-(-rows // _ROWS), 1, 1)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """`F.layer_norm(x, (64,), weight, bias, eps)` for contiguous fp16 `[..., 64]` (same bits)."""
    if x.shape[-1] != HEAD_DIM or not _ok(x, weight, bias) or weight.shape != (HEAD_DIM,) or bias.shape != (HEAD_DIM,):
        msg = "ln_rope.layer_norm: contiguous 8-byte aligned fp16 [..., 64] input and [64] weights"
        raise ValueError(msg)
    y = torch.empty_like(x)
    rows = x.numel() // HEAD_DIM
    if rows:
        load(x.device).launch("ln64", _grid(rows), (128, 1, 1), x, weight, bias, y, rows, eps)
    return y


def qkv_ln_rope(  # noqa: PLR0913 - the projection, both norms' affines, the rotary table and eps
    qkv: torch.Tensor,
    heads: int,
    *,
    q_norm: tuple[torch.Tensor, torch.Tensor],
    k_norm: tuple[torch.Tensor, torch.Tensor],
    enc: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`[B, N, heads * 192]` qkv, `(H, 64, 3)` per token -> q, k, v `[B, N, heads, 64]`.

    q = `apply_rotary(enc, LN_q(q))`, k likewise, v as is, in the float16 PyTorch ops' bits. `q_norm`, `k_norm`:
    `(weight, bias)` of `[64]`; `enc`: `[2, B, N, 64]` cos, sin (any shape with that memory layout).
    """
    b, n, c = qkv.shape
    if (
        c != heads * 3 * HEAD_DIM
        or not _ok(qkv, enc, *q_norm, *k_norm)
        or enc.numel() != 2 * b * n * HEAD_DIM
        or any(t.shape != (HEAD_DIM,) for t in (*q_norm, *k_norm))
    ):
        msg = "ln_rope.qkv_ln_rope: contiguous 8-byte aligned fp16 operands of the documented shapes"
        raise ValueError(msg)
    q, k, v = (qkv.new_empty(b, n, heads, HEAD_DIM) for _ in range(3))
    rows = b * n * heads
    if rows:
        load(qkv.device).launch(
            "qkv_ln_rope64", _grid(rows), (128, 1, 1), qkv, enc, *q_norm, *k_norm, q, k, v, rows, heads, eps
        )
    return q, k, v
