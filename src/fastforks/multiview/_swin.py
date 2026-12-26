"""UniMatch's single-head (shifted) split-window attention with one key/value projection per view."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastforks._core.patch import base_type
from fastforks._core.tracing import in_onnx_export
from fastforks.shared import sdpa
from fastforks.shared.activations import linear_gelu

if TYPE_CHECKING:
    from .models.depthsplat.net import mv_transformer as depth
    from .models.mvsplat.net.backbone import multiview_transformer as mv

    Block = depth.TransformerBlock | mv.TransformerBlock
    Layer = depth.TransformerLayer | mv.TransformerLayer

CrossAttention = Literal["fused", "sdpa", "matmul"]

# the shift mask: cuDNN where it supports the call (sm_120, [8, 4, 640, 4480] fp16: 1.29 ms, memory-efficient 3.04 ms)
_MASKED = (SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH)


def reuse_projections(views: int) -> bool:
    """A two-view pair has only one neighbour per view, so no projections are repeated."""
    return views - 1 > 1 and not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


def window_pixels(h: int, w: int, s: int, shift: bool, device: torch.device) -> torch.Tensor:  # noqa: FBT001
    """Source pixel `y * w + x` of each window position (window-major, then row-major), after the half-window roll."""
    hs, ws = h // s, w // s
    y = (torch.arange(h, device=device) + (hs // 2 if shift else 0)) % h
    x = (torch.arange(w, device=device) + (ws // 2 if shift else 0)) % w
    return (y.view(s, 1, hs, 1) * w + x.view(1, s, 1, ws)).flatten()


def _pixel_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, cross: CrossAttention
) -> torch.Tensor:
    """Preserve each portable network's attention arithmetic and pixel-major key order."""
    scale = q.shape[-1] ** 0.5
    if cross == "sdpa":
        if mask is not None and in_onnx_export():
            # TensorRT 11.4 can produce NaNs with a per-window bias broadcast over the batch.
            # Put windows on the batch axis and broadcast across views on the head axis instead.
            y = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k.transpose(0, 1),
                v.transpose(0, 1),
                attn_mask=mask.transpose(0, 1),
                scale=1 / scale,
            )
            return y.transpose(0, 1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1 / scale)
    scores = (q @ k.transpose(-1, -2).contiguous()) / scale
    if mask is not None:
        scores += mask
    return scores.softmax(-1) @ v


def _neighbor_mask(mask: torch.Tensor, neighbors: int) -> torch.Tensor:
    """Map the upstream pixel-major mask columns to neighbor-major keys."""
    if neighbors == 1:
        return mask[None]
    n = mask.shape[-1]
    cols = (
        torch.arange(n, device=mask.device)[None] * neighbors + torch.arange(neighbors, device=mask.device)[:, None]
    ) % n
    return mask.index_select(2, cols.flatten())[None]


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v)
    with sdpa_kernel(list(sdpa.backends() or _MASKED), set_priority=True):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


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
    cross: CrossAttention = "fused",
) -> torch.Tensor:
    """`single_head_split_window_attention` (a `TransformerLayer.window_attention` override).

    The windows are the heads. One gather rolls and splits each tensor. The fused path gathers keys neighbour-major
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
    if cross == "fused":
        keys = (rows.view(b, 1, m, 1) * hw + pix.view(1, s * s, 1, n)).flatten()
    else:
        keys = (pix.view(1, s * s, n, 1) + rows.view(b, 1, 1, m) * hw).flatten()
    q = q.reshape(b * hw, c).index_select(0, flat).view(b, s * s, n, c)
    k, v = (t.reshape(-1, c).index_select(0, keys).view(b, s * s, m * n, c) for t in (k, v))
    if cross != "fused":
        bias = attn_mask.repeat(1, 1, m)[None] if with_shift and attn_mask is not None else None
        att = _pixel_attention(q, k, v, bias, cross)
    else:
        mask = _neighbor_mask(attn_mask.to(_compute_dtype(q)), m) if with_shift and attn_mask is not None else None
        att = _attention(q, k, v, mask)
    out = att.new_empty(b, h * w, c)
    out[:, pix.view(s * s, n)] = att
    return out


def cross_view_attention(attn: Any, qkv: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a UNet's `QKVAttentionLegacy`
    """`QKVAttentionLegacy.forward` of one scene (the pixels of all views attend to each other) by `sdpa`."""
    v, _, t = qkv.shape
    if not attn.use_cross_view_self_attn or v != attn.n_frames:
        return base_type(attn).forward(attn, qkv)
    q, k, x = qkv.view(v, attn.n_heads, 3, -1, t).permute(2, 1, 0, 4, 3).flatten(2, 3)[:, None]  # [1, heads, v t, c]
    y = F.scaled_dot_product_attention(q, k, x)
    return y.view(attn.n_heads, v, t, -1).permute(1, 0, 3, 2).reshape(v, -1, t)


def _cross_attention_ffn(layer: Layer, source: torch.Tensor, target: torch.Tensor, kw: dict) -> torch.Tensor:
    """Swin cross attention + FFN: query row `r` attends to rows `kw["rows"][r]` of `target` (the block's input)."""
    k, v = layer.k_proj(target), layer.v_proj(target)  # once per view, not once per view and neighbour
    message = window_attention(layer, layer.q_proj(source), k, v, with_shift=layer.with_shift, **kw)
    return source + layer.norm2(layer.mlp(torch.cat([source, layer.norm1(layer.merge(message))], dim=-1)))


def _window_blocks(
    layers: torch.nn.ModuleList, x: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor, grid: tuple[int, int, int]
) -> torch.Tensor:
    """Run each pair of self and cross attention in the same window order.

    Both use the same shift. Group the input once before projecting, then gather whole key and
    value windows for the neighbors. The cross query uses the self-attention result, while its keys
    and values still come from the original block input. Only the final sum needs the inverse roll.
    """
    h, w, splits = grid
    batch, length, channels = x.shape
    heads, dtype = splits * splits, _compute_dtype(x)
    n = length // heads
    offsets = torch.arange(batch, device=x.device)[:, None] * length
    keys = (rows[:, None, :] * heads + torch.arange(heads, device=x.device)[None, :, None]).flatten()
    cross_mask = _neighbor_mask(mask, rows.shape[1])
    indices = {}
    for shift in (False, True):
        pix = window_pixels(h, w, splits, shift, x.device)
        inv = torch.empty_like(pix).scatter_(0, pix, torch.arange(length, device=x.device))
        indices[shift] = (offsets + pix).flatten(), (offsets + inv).flatten()

    def windows(t: torch.Tensor) -> torch.Tensor:
        return t.view(batch, heads, n, channels)

    def neighbors(t: torch.Tensor) -> torch.Tensor:
        return t.view(-1, n, channels).index_select(0, keys).view(batch, heads, -1, channels)

    for layer in layers:
        block = cast("Block", layer)
        sa, ca = block.self_attn, block.cross_attn_ffn
        shift = sa.with_shift
        take, restore = indices[shift]
        z = x.reshape(-1, channels).index_select(0, take).view(batch, length, channels)
        kv = z.to(dtype)  # once, not in every projection
        att = _attention(
            windows(sa.q_proj(kv)), windows(sa.k_proj(kv)), windows(sa.v_proj(kv)), mask[None] if shift else None
        )
        y = z + sa.norm1(sa.merge(att.reshape_as(z)))
        query = y.to(dtype)
        msg = _attention(
            windows(ca.q_proj(query)), neighbors(ca.k_proj(kv)), neighbors(ca.v_proj(kv)), cross_mask if shift else None
        )
        msg = ca.norm1(ca.merge(msg.reshape_as(y)))
        hidden = linear_gelu(cast("torch.nn.Linear", ca.mlp[0]), torch.cat([query, msg.to(dtype)], dim=-1))
        out = y + ca.norm2(ca.mlp[2](hidden))
        x = out.reshape(-1, channels).index_select(0, restore).view_as(x)
    return x


def swin_transformer(  # noqa: PLR0913 - two networks share this window layout
    layers: torch.nn.ModuleList,
    features: list[torch.Tensor],
    *,
    num_splits: int,
    mask: torch.Tensor,
    nn_matrix: torch.Tensor | None = None,
    cross: CrossAttention = "fused",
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
    if cross == "fused" and x.is_cuda and num_splits > 1:
        x = _window_blocks(layers, x.contiguous(), rows, mask, (h, w, num_splits))
        return list(x.view(views * b, h, w, c).permute(0, 3, 1, 2).chunk(views))
    kw = {"num_splits": num_splits, "h": h, "w": w, "attn_mask": mask, "rows": rows, "cross": cross}
    for layer in layers:
        block = cast("Block", layer)
        y = block.self_attn(x, x, height=h, width=w, shifted_window_attn_mask=mask, attn_num_splits=num_splits)
        x = _cross_attention_ffn(block.cross_attn_ffn, y, x, kw)
    return list(x.view(views * b, h, w, c).permute(0, 3, 1, 2).chunk(views))
