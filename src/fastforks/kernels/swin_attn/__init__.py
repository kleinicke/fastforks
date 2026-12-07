"""swin_attn: Swin v1 window attention (12 x 12 windows, head dim 32) with the bias and the shift mask in the kernel.

`softmax(q k^T / sqrt(32) + bias + mask) v` per window and head, fp16 in / out with fp32 accumulation (P in fp16, as
flash attention). The relative position bias is read from its `[nH, N, N]` table and the shifted-window mask follows
from the window's grid position, so the `bias + mask` sum is never materialised (SDPA reads a `[nW, nH, N, N]` mask).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

WINDOW, HEAD_DIM = 12, 32
KERNEL = "swin_attn_w12_k6"
SIGNATURES = {KERNEL: "ppppp" + "lii" + "iii" + "f"}  # q k v o bias, window / token / head stride, ...
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_SCALE_LOG2 = math.log2(math.e) / math.sqrt(HEAD_DIM)
_N = WINDOW * WINDOW


def supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether `attention` takes these `[B, nW, nH, N, Dh]` views (fp16 CUDA, N = 144, Dh = 32, 16-byte rows)."""
    if q.dim() != 5 or q.shape[3:] != (_N, HEAD_DIM) or q.dtype != torch.float16 or not q.is_cuda:  # noqa: PLR2004
        return False
    b, nw = q.shape[:2]
    s = q.stride()
    return (
        all(t.shape == q.shape and t.stride() == s and t.dtype == q.dtype and t.data_ptr() % 16 == 0 for t in (q, k, v))
        and s[4] == 1
        and all(x % 8 == 0 for x in s[:4])
        and (b == 1 or s[0] == nw * s[1])
    )


def attention(  # noqa: PLR0913, PLR0917
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, grid_w: int, shift: int
) -> torch.Tensor:
    """`[B, nW, N, nH, 32]` window attention of `[B, nW, nH, N, 32]` views (`supported`) with an `[nH, N, N]` bias.

    The windows of each image form a grid `grid_w` wide; `shift` > 0 masks the last window row and column as
    upstream's shifted-window mask (`BasicLayer.forward`'s region labels).
    """
    b, nw, nh = q.shape[:3]
    if not supported(q, k, v) or bias.shape != (nh, _N, _N) or bias.dtype != q.dtype or not bias.is_contiguous():
        msg = "swin_attn: q, k, v must be fp16 CUDA [B, nW, nH, 144, 32] views with 16-byte rows; bias [nH, 144, 144]"
        raise ValueError(msg)
    if nw % grid_w or not 0 <= shift < WINDOW:
        msg = f"swin_attn: {nw} windows are not a grid {grid_w} wide, or shift {shift} is out of range"
        raise ValueError(msg)
    o = q.new_empty((b, nw, _N, nh, HEAD_DIM))
    s = q.stride()
    load(q.device).launch(
        KERNEL, (nh, b * nw, 1), (288, 1, 1), q, k, v, o, bias, s[1], s[3], s[2], nw, grid_w, shift, _SCALE_LOG2
    )
    return o
