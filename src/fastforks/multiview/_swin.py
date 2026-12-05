"""UniMatch's single-head (shifted) split-window attention as one fused attention (DepthSplat, MVSplat kernels)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastforks.shared import sdpa

# the shift mask: cuDNN where it supports the call (sm_120, [8, 4, 640, 4480] fp16: 1.29 ms, memory-efficient 3.04 ms)
_MASKED = (SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH)


def window_pixels(h: int, w: int, s: int, shift: bool, device: torch.device) -> torch.Tensor:  # noqa: FBT001
    """Source pixel `y * w + x` of each window position (window-major, then row-major), after the half-window roll."""
    hs, ws = h // s, w // s
    y = (torch.arange(h, device=device) + (hs // 2 if shift else 0)) % h
    x = (torch.arange(w, device=device) + (ws // 2 if shift else 0)) % w
    return (y.view(s, 1, hs, 1) * w + x.view(1, s, 1, ws)).flatten()


def window_attention(  # noqa: PLR0913 - `single_head_split_window_attention`'s arguments
    _layer: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_splits: int,
    with_shift: bool,
    h: int,
    w: int,
    attn_mask: torch.Tensor | None,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """`single_head_split_window_attention` (a `TransformerLayer.window_attention` override): no score tensor.

    The windows are the heads. Roll and window split are one gather per tensor; the keys are gathered neighbour-major
    (softmax does not depend on the key order) with the shift mask's columns in the same order (upstream repeats the
    mask per neighbour over its pixel-major keys: key `p * m + n` gets column `(p * m + n) % L`). `rows` `[B, m]`:
    query row `r` attends to the rows `rows[r]` of `k` / `v` `[R, L, C]` (cross attention without stacked copies).
    """
    b, _, c = q.shape
    s, n, hw = num_splits, h * w // (num_splits * num_splits), h * w
    if rows is None:  # k: [B, L, C] or [B, m, L, C]
        m = k.shape[1] if k.dim() == 4 else 1  # noqa: PLR2004 - [B, N-1, L, C] cross-view keys
        rows = torch.arange(b * m, device=q.device).view(b, m)
    m = rows.shape[1]
    pix = window_pixels(h, w, s, with_shift, q.device)
    flat = (torch.arange(b, device=q.device).view(b, 1) * hw + pix).flatten()
    keys = (rows.view(b, 1, m, 1) * hw + pix.view(1, s * s, 1, n)).flatten()
    q = q.reshape(b * hw, c).index_select(0, flat).view(b, s * s, n, c)
    k, v = (t.reshape(-1, c).index_select(0, keys).view(b, s * s, m * n, c) for t in (k, v))
    if with_shift and attn_mask is not None:
        dtype = torch.get_autocast_dtype(q.device.type) if torch.is_autocast_enabled(q.device.type) else q.dtype
        cols = (torch.arange(n, device=q.device).view(1, n) * m + torch.arange(m, device=q.device).view(m, 1)) % n
        mask = attn_mask.to(dtype).index_select(2, cols.flatten())[None]
        with sdpa_kernel(list(sdpa.backends() or _MASKED), set_priority=True):
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # scale 1 / sqrt(C) as upstream
    else:
        att = F.scaled_dot_product_attention(q, k, v)
    out = att.new_empty(b, h * w, c)
    out[:, pix.view(s * s, n)] = att
    return out
