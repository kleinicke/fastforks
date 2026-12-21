"""The elementwise steps of LightGlue's packed float16 matcher in one pass each, in the bits of the PyTorch ops.

`fastforks.shared.lightglue.batched` with float16 GEMM operands: per layer, the PyTorch ops read and write the token
buffers about 25 times around the 8 GEMMs and 2 attention calls (a copy, a stack and five elementwise kernels for the
rotary encoding; LayerNorm, GELU and a cast in each FFN; the residual add and its float16 copy). Here:
- `qkv_rope`: the self-attention's split of the interleaved Wqkv output and the rotary encoding of q and k;
- `ln_gelu`: the FFN's LayerNorm, GELU and cast to the float16 operand of its second GEMM;
- `residual`: the residual add and the float16 copy the next GEMMs read.

Each takes its GEMM's float32 product without the bias and adds the bias first: `mm(out_dtype=float32)` costs ~17 us of
host time per call, `addmm` with the bias ~33 us. With a float32 output, `acc + bias` rounds once either way.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"qkv_rope64_f32": "pppppppli", "ln_gelu512_f32": "ppppplf", "residual_shadow_f32": "ppppli"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
HEAD_DIM = 64
WIDTH = 512  # the FFN's hidden width (2 x the descriptor dim 256)


def _ok(*tensors: torch.Tensor, dtype: torch.dtype = torch.float32) -> bool:
    return all(t.dtype == dtype and t.is_cuda and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors)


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
