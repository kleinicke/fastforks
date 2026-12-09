"""UniMatch's single-head (shifted) split-window attention as one fused attention (DepthSplat, MVSplat kernels)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastforks.shared import sdpa

# the shift mask: cuDNN where it supports the call (sm_120, [8, 4, 640, 4480] fp16: 1.29 ms, memory-efficient 3.04 ms)
_MASKED = (SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH)


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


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
        cols = (torch.arange(n, device=q.device).view(1, n) * m + torch.arange(m, device=q.device).view(m, 1)) % n
        mask = attn_mask.to(_compute_dtype(q)).index_select(2, cols.flatten())[None]
        with sdpa_kernel(list(sdpa.backends() or _MASKED), set_priority=True):
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # scale 1 / sqrt(C) as upstream
    else:
        att = F.scaled_dot_product_attention(q, k, v)
    out = att.new_empty(b, h * w, c)
    out[:, pix.view(s * s, n)] = att
    return out


def _cross_attention_ffn(layer: torch.nn.Module, source: torch.Tensor, target: torch.Tensor, kw: dict) -> torch.Tensor:
    """Swin cross attention + FFN: query row `r` attends to rows `kw["rows"][r]` of `target` (the block's input)."""
    k, v = layer.k_proj(target), layer.v_proj(target)  # once per view, not once per view and neighbour  # ty: ignore[call-non-callable]
    message = window_attention(layer, layer.q_proj(source), k, v, with_shift=layer.with_shift, **kw)  # ty: ignore[call-non-callable, invalid-argument-type]
    return source + layer.norm2(layer.mlp(torch.cat([source, layer.norm1(layer.merge(message))], dim=-1)))  # ty: ignore[call-non-callable]


def swin_transformer(
    layers: torch.nn.ModuleList,
    features: list[torch.Tensor],
    *,
    num_splits: int,
    mask: torch.Tensor,
    nn_matrix: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """UniMatch's single-head swin `MultiViewFeatureTransformer` layers without `[N * B, N - 1, L, C]` key stacks.

    `features`: per view `[B, C, H, W]`; the keys of view `v` are its `batch_features` neighbours (`nn_matrix`
    `[B, N, m + 1]` without its first column, else the other views in order), read as rows of the block input.
    """
    b, c, h, w = features[0].shape
    views, device = len(features), features[0].device
    if nn_matrix is None:
        j, v = torch.arange(views - 1, device=device), torch.arange(views, device=device)
        nb = (j.view(1, -1) + (j.view(1, -1) >= v.view(-1, 1))).view(views, 1, -1)
    else:
        nb = nn_matrix[:, :, 1:].transpose(0, 1)  # [N, B, m]
    rows = (nb * b + torch.arange(b, device=device).view(1, b, 1)).flatten(0, 1)
    x = torch.cat(features).flatten(2).transpose(1, 2)  # [N * B, L, C]
    mask = mask.to(_compute_dtype(x))  # once, not per window attention
    kw = {"num_splits": num_splits, "h": h, "w": w, "attn_mask": mask, "rows": rows}
    for block in layers:
        y = block.self_attn(x, x, height=h, width=w, shifted_window_attn_mask=mask, attn_num_splits=num_splits)  # ty: ignore[call-non-callable]
        x = _cross_attention_ffn(block.cross_attn_ffn, y, x, kw)  # ty: ignore[invalid-argument-type]
    return list(x.view(views * b, h, w, c).permute(0, 3, 1, 2).chunk(views))
