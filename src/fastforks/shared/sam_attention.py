"""Relative-position attention for SAM, SAM-HQ and ViTMatte (decomposed bias `rel_h[q, kh] + rel_w[q, kw]`).

Two exact forms of upstream's `attn = (q * scale) @ k^T + rel_h + rel_w`:

- `augmented` (default): the bias folded into a dot product of head dim `d + h + w` (padded to a multiple of 8), so
  flash never materialises the N x N matrix (SAM global attention: 64 + 64 + 64 = 192).
- `biased`: SDPA at head dim `d` with the bias as a dense float mask, built in query-row / head chunks of at most
  `MASK_BYTES`; heads are grouped only up to `HEAD_GROUP_BYTES` (SAM's 64 x 64 grid: one 32 MiB head per call, as
  fast as four and 190 MiB less peak memory), and windows (all heads of one fit) batched up to the same bound. Used on
  CUDA when the SDPA policy has no flash (`shared.sdpa`: PyTorch's Windows wheels). Global attention: an augmented head
  dim above cuDNN's 128 leaves `augmented` the memory-efficient backend (fp16 `[1, 12, 4096, 192]` on an RTX 5060 Ti:
  10.8 ms) while the masked call runs cuDNN (3.1 ms; Linux flash on the augmented form: 3.4 ms). 14 x 14 windows
  (augmented dim 96, which cuDNN takes) are faster masked too: SAM-B's 25 windows x 12 heads 0.60 -> 0.48 ms in fp16,
  2.27 -> 1.49 ms in fp32 (efficient backend), ViTMatte-B's 60 windows 1.68 -> 1.22 ms. The mask is `rel_h + rel_w`
  in the activation dtype, as upstream adds it.

`use_biased` makes the choice (logged once per process); `attend` applies it.

`attend_rp` (kernels mode) runs head dim 64 on `flash_hacc.attention_rp` instead: the two relative terms enter as
`[B, heads, N, h]` / `[B, heads, N, w]` tables added inside the kernel, with neither the augmented operands nor a mask.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from fastforks.shared import sdpa

CUDNN_MAX_HEAD_DIM = 128  # fixed: PyTorch's cuDNN SDPA head-dim limit
MASK_BYTES = 128 * 1024**2  # memory bound of one dense-mask chunk; the result does not depend on it
HEAD_GROUP_BYTES = 32 * 1024**2  # bound of a chunk that spans several heads (smaller row chunks cost time)

Rel = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def augmented_dim(d: int, hw: tuple[int, int]) -> int:
    """Head dim of the `augmented` operands: `d + h + w`, padded to a multiple of 8."""
    n = d + hw[0] + hw[1]
    return n + -n % 8


def use_biased(qkv: torch.Tensor, d: int, hw: tuple[int, int]) -> bool:
    """Whether this call runs `biased` rather than `augmented` (see the module docstring)."""
    if not qkv.is_cuda or torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled():
        return False
    return needs_bias(d, hw)


def needs_bias(d: int, hw: tuple[int, int]) -> bool:
    """The rule of `use_biased` for a CUDA call: the SDPA policy excludes flash."""
    chosen = sdpa.backends()
    if chosen is None or SDPBackend.FLASH_ATTENTION in chosen:
        return False
    _log_biased(augmented_dim(d, hw))
    return True


@functools.cache
def _log_biased(dim: int) -> None:
    logging.getLogger("fastforks").info(
        "SAM relative-position attention: the SDPA policy has no flash, so it runs as SDPA with a dense bias mask "
        "(augmented head dim %d; cuDNN takes at most %d)",
        dim,
        CUDNN_MAX_HEAD_DIM,
    )


def biased(qkv: torch.Tensor, nh: int, rel: Rel, hw: tuple[int, int]) -> torch.Tensor:
    """Packed qkv `[B, N, 3C]` -> attention output `[B, heads, N, d]`: SDPA at head dim `d` with a dense bias mask."""
    rh, rw, _ = rel
    b, n, c3 = qkv.shape
    d = c3 // 3 // nh
    h, w = hw
    q, k, v = qkv.view(b, n, 3, nh, d).unbind(2)
    r_q = q.reshape(b, h, w, nh, d)
    rel_h = torch.einsum("bhwnc,hkc->bnhwk", r_q, rh).reshape(b, nh, n, h, 1)
    rel_w = torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, nh, n, 1, w)
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    out = qt.new_empty(b, nh, n, d)
    per_head = n * n * qkv.element_size()
    heads = max(1, min(nh, HEAD_GROUP_BYTES // per_head))
    batch = max(1, HEAD_GROUP_BYTES // (nh * per_head)) if heads == nh else 1  # windows: many per call
    rows = n if heads > 1 else max(1, min(n, MASK_BYTES // (n * qkv.element_size())))
    for i in range(0, b, batch):
        bs = slice(i, i + batch)
        for j in range(0, nh, heads):
            hs = slice(j, j + heads)
            for r in range(0, n, rows):
                rs = slice(r, r + rows)
                mask = (rel_h[bs, hs, rs] + rel_w[bs, hs, rs]).flatten(-2)
                out[bs, hs, rs] = F.scaled_dot_product_attention(
                    qt[bs, hs, rs], kt[bs, hs], vt[bs, hs], attn_mask=mask, scale=d**-0.5
                )
    return out


def attend(qkv: torch.Tensor, nh: int, rel: Rel, hw: tuple[int, int]) -> torch.Tensor:
    """Packed qkv `[B, N, 3C]` -> attention output `[B, heads, N, d]` (before the output projection)."""
    if use_biased(qkv, qkv.shape[-1] // 3 // nh, hw):
        return biased(qkv, nh, rel, hw)
    qa, ka, va, d = augmented(qkv, nh, rel, hw)
    return F.scaled_dot_product_attention(qa, ka, va, scale=1.0)[..., :d]


def augmented(
    qkv: torch.Tensor, nh: int, rel: tuple[torch.Tensor, torch.Tensor, torch.Tensor], hw: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Packed qkv `[B, N, 3C]` -> SDPA operands `q', k', v'` `[B, heads, N, Dp]` (to run with `scale=1`), head dim.

    `rel`: the relative-position tables `Rh [h, h, d]`, `Rw [w, w, d]` and `onehot_keys(h, w)`.
    """
    rh, rw, onehot = rel
    b, n, c3 = qkv.shape
    d = c3 // 3 // nh
    h, w = hw
    q, k, v = qkv.view(b, n, 3, nh, d).unbind(2)
    r_q = q.reshape(b, h, w, nh, d)
    pad = -(d + h + w) % 8
    qt = q.transpose(1, 2)
    if (
        qkv.is_cuda
        and qkv.dtype == torch.float16
        and not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())
    ):
        # Write each relative plane directly, so the two projections and the value padding need no shared temporary.
        shape = (b, nh, n, d + h + w + pad)
        qa = qt.new_empty(shape)
        torch.mul(qt, d**-0.5, out=qa[..., :d])
        qa[..., d : d + h].copy_(torch.einsum("bhwnc,hkc->bnhwk", r_q, rh).reshape(b, nh, n, h))
        qa[..., d + h : d + h + w].copy_(torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, nh, n, w))
        qa[..., d + h + w :].zero_()
        ka = qt.new_empty(shape)
        ka[..., :d].copy_(k.transpose(1, 2))
        ka[..., d : d + h + w].copy_(onehot)
        ka[..., d + h + w :].zero_()
        va = qt.new_empty(shape)
        va[..., :d].copy_(v.transpose(1, 2))
        va[..., d:].zero_()
        return qa, ka, va, d
    rel_h = torch.einsum("bhwnc,hkc->bnhwk", r_q, rh).reshape(b, nh, n, h)
    rel_w = torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, nh, n, w)
    # zero columns by padding: a zeros tensor is a constant the MLX twin would fold and keep resident
    qa = F.pad(torch.cat([qt * d**-0.5, rel_h, rel_w], -1), (0, pad))
    ka = F.pad(torch.cat([k.transpose(1, 2), onehot.expand(b, nh, n, h + w)], -1), (0, pad))
    va = F.pad(v.transpose(1, 2), (0, h + w + pad))
    return qa, ka, va, d


def attend_rp(
    qkv: torch.Tensor, nh: int, rel: Rel, hw: tuple[int, int], *, fp16_scores: bool = False
) -> torch.Tensor | None:
    """Packed qkv `[B, N, 3C]` -> `[B, N, C]` on `flash_hacc.attention_rp`, or None if the kernel does not take it.

    Head dim 64 (AMD GPUs: or 80), an even grid width, fp16 CUDA operands without autograd (kernels mode).
    `fp16_scores` only for callers whose raw scores stay far below the fp16 range (`flash_hacc`).
    """
    from fastforks.kernels import flash_hacc  # noqa: PLC0415 - kernels mode only

    b, n, c3 = qkv.shape
    d, (h, w) = c3 // 3 // nh, hw
    if not qkv.is_cuda or d not in flash_hacc.RP_DIMS or w % 2 or torch.is_grad_enabled():
        return None
    rh, rw, _ = rel
    q, k, v = (t.transpose(1, 2) for t in qkv.view(b, n, 3, nh, d).unbind(2))
    # q copied once to `[B, h, w, heads, d]`; the height terms as one bmm per (image, row) written in the token-major
    # layout the kernel reads through its strides (the einsum copied q twice and its output once; same bits).
    r_q = q.transpose(1, 2).reshape(b, h, w, nh, d).contiguous()
    rh_t = rh.transpose(1, 2).expand(b, h, d, rh.shape[1]).reshape(b * h, d, rh.shape[1])
    rel_h = torch.bmm(r_q.view(b * h, w * nh, d), rh_t).view(b, n, nh, -1).transpose(1, 2)
    rel_w = torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, nh, n, w)
    try:
        o = flash_hacc.attention_rp(q, k, v, rel_h, rel_w, w, fp16_scores=fp16_scores)
    except ValueError:  # an operand the kernel does not take (dtype, alignment): the caller's SDPA route
        return None
    return o.transpose(1, 2).reshape(b, n, c3 // 3)


def attend_rows(  # noqa: PLR0913, PLR0917 - the operands
    qkv: torch.Tensor, bias: torch.Tensor, nh: int, rel: Rel, grid: tuple[int, int], window: tuple[int, int]
) -> torch.Tensor:
    """The qkv rows `[gh * gw, 3C]` of the unpadded token grid -> attention output rows `[gh * gw, C]` (before proj).

    Windowed (`window` smaller than `grid`) or global attention as upstream: the grid is zero-padded to whole windows
    before the qkv projection, so padded tokens take `bias` (the qkv of a zero row). Windowed attention in fp16 on
    CUDA with flash runs the `sam_ops` kernels (partition + augmented operands in one pass, SDPA, un-partition in one
    pass; SAM ViT-H 1024 x 1024: 136.4 -> 124.9 ms). Global attention at head dim 64 runs `attend_rp` (fp32 scores;
    SAM ViT-B 1024 x 1024: 31.7 -> 22.4 ms, ViT-L 69.7 -> 57.4 ms; on the windows too it is slower than `sam_ops`);
    anything else the same steps in PyTorch through `attend` (at 64 + 64 relative columns the einsum on tensor cores
    beats the `sam_ops` CUDA-core dot products: ViT-B 32.1 -> 33.5 ms with that kernel).
    """
    from fastforks.kernels import sam_ops  # noqa: PLC0415 - kernels mode only

    (gh, gw), (wh, ww) = grid, window
    c = qkv.shape[-1] // 3
    d = c // nh
    if window != grid and not use_biased(qkv, d, window):
        packed = sam_ops.pack(qkv, bias, nh, rel[0], rel[1], grid, window)
        if packed is not None:
            qa, ka, va, d = packed
            out = sam_ops.unpack(F.scaled_dot_product_attention(qa, ka, va, scale=1.0), d, grid, window)
            if out is not None:
                return out
    if window == grid and (o := attend_rp(qkv.view(1, gh * gw, 3 * c), nh, rel, grid)) is not None:
        return o.view(gh * gw, c)
    hp, wp = gh + -gh % wh, gw + -gw % ww
    x = qkv.view(1, gh, gw, 3 * c)
    if (hp, wp) != (gh, gw):
        x = torch.cat([x, bias.expand(1, gh, wp - gw, 3 * c)], 2)
        x = torch.cat([x, bias.expand(1, hp - gh, wp, 3 * c)], 1)
    x = x.view(hp // wh, wh, wp // ww, ww, 3 * c).transpose(1, 2).reshape(-1, wh * ww, 3 * c)
    o = attend(x, nh, rel, window).transpose(1, 2).reshape(hp // wh, wp // ww, wh, ww, c)
    return o.transpose(1, 2).reshape(hp, wp, c)[:gh, :gw].reshape(gh * gw, c)


# ------------------------------------------------------------------------------------------------ SAM ViT blocks
def window_partition(x: torch.Tensor, ws: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """`[B, H, W, C]` -> zero-padded `[B * windows, ws, ws, C]` and the padded size (upstream `window_partition`)."""
    b, h, w, c = x.shape
    ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, c)
    return x, (hp, wp)


def window_unpartition(x: torch.Tensor, ws: int, pad_hw: tuple[int, int], hw: tuple[int, int]) -> torch.Tensor:
    """Inverse of `window_partition` (upstream `window_unpartition`)."""
    (hp, wp), (h, w) = pad_hw, hw
    b = x.shape[0] // (hp * wp // ws // ws)
    x = x.view(b, hp // ws, wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, :h, :w] if (hp > h or wp > w) else x


def onehot_keys(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """`[h * w, h + w]`: row `(kh, kw)` has a 1 in column `kh` and in column `h + kw`."""
    eye_h = torch.eye(h, device=device, dtype=dtype)
    eye_w = torch.eye(w, device=device, dtype=dtype)
    return torch.cat([eye_h.repeat_interleave(w, 0), eye_w.repeat(h, 1)], 1)


def attention(blk: Any, x: torch.Tensor, rel: Rel) -> torch.Tensor:  # noqa: ANN401 - upstream Block
    """Upstream `Attention.forward` (relative positions) through SDPA: `[B, H, W, C]` -> `[B, H, W, C]`."""
    a = blk.attn
    b, h, w, c = x.shape
    qkv = a.qkv(x.reshape(b, h * w, c))
    o = attend(qkv, a.num_heads, rel, (h, w))
    return a.proj(o.transpose(1, 2).reshape(b, h, w, c))
