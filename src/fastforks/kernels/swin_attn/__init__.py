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
MAP_KERNEL = "swin_attn_map_w12_k6"
SIGNATURES = {
    KERNEL: "ppppp" + "lii" + "iii" + "f",  # q k v o bias, window / token / head stride, ...
    MAP_KERNEL: "pppp" + "iii" + "f",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_SCALE_LOG2 = math.log2(math.e) / math.sqrt(HEAD_DIM)
_N = WINDOW * WINDOW
_BLOCK = (96 if torch.version.hip else 288, 1, 1)  # `swin_attn.hip.cu`: three waves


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
        KERNEL, (nh, b * nw, 1), _BLOCK, q, k, v, o, bias, s[1], s[3], s[2], nw, grid_w, shift, _SCALE_LOG2
    )
    return o


def attention_map(
    qkv: torch.Tensor, size: tuple[int, int], bias: torch.Tensor, pad: torch.Tensor, shift: int
) -> torch.Tensor:
    """`attention` between maps: the projections `[B, H * W, 3 * C]` -> `[B, H * W, C]`, both in image order.

    The windows are those of the map zero-padded to multiples of 12 and rolled by (-shift, -shift). `pad` `[3 * C]`: the
    bias of the qkv projection, which is what it makes of a zero padding token.
    """
    b, n, width = qkv.shape
    h, w = size
    nh = bias.shape[0]
    tensors = (qkv, bias, pad)
    if any(t.dtype != torch.float16 or not t.is_cuda or not t.is_contiguous() or t.data_ptr() % 16 for t in tensors):
        msg = "swin_attn: expected aligned contiguous fp16 CUDA tensors"
        raise ValueError(msg)
    if n != h * w or width != 3 * nh * HEAD_DIM or bias.shape != (nh, _N, _N) or pad.shape != (width,):
        msg = "swin_attn: expected qkv [B, H * W, 3 * nH * 32], bias [nH, 144, 144] and pad [3 * nH * 32]"
        raise ValueError(msg)
    if not 0 <= shift < WINDOW:
        msg = f"swin_attn: shift {shift} is out of range"
        raise ValueError(msg)
    o = qkv.new_empty((b, n, nh * HEAD_DIM))
    windows = -(-h // WINDOW) * -(-w // WINDOW)
    load(qkv.device).launch(MAP_KERNEL, (nh, b * windows, 1), _BLOCK, qkv, o, bias, pad, h, w, shift, _SCALE_LOG2)
    return o
