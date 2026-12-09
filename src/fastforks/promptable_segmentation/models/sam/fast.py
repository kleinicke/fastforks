"""SAM input handling and the portable image-encoder forward (`segment_anything/fast.py`, "friendly" path).

- input: upstream `ResizeLongestSide` (PIL bilinear on uint8, longest side `image_size`), normalise, zero-pad
  bottom-right to a square. On the CPU PIL itself resizes (bit-exact); on CUDA `pil_bilinear` (separable antialiased
  passes with uint8 rounding in between, like PIL; <= 0.1 % of pixels differ by 1 LSB).
- encoder: same maths as upstream `ImageEncoderViT.forward`; the attention with the decomposed relative-position bias
  `rel_h[q, kh] + rel_w[q, kw]` runs through SDPA by folding the bias into an augmented dot product
  (`q' = [q * scale, rel_h, rel_w]`, `k' = [k, onehot(kh), onehot(kw)]`, padded to a multiple of 8; `v` zero-padded to
  the same head dim so the flash kernel takes it), never materialising the N x N attention matrix; without flash
  (Windows) the blocks run SDPA with a chunked dense bias mask instead (`shared.sam_attention`: faster than cuDNN or
  the efficient backend on the augmented form). The neck's `LayerNorm2d`s run channels-last through `F.layer_norm`
  (float32 statistics for float16 activations). `encode_early` also returns the first global-attention block's output
  (HQ-SAM's early feature).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from fastforks.shared.sam_attention import Rel, attention, onehot_keys, window_partition, window_unpartition

from .net.image_encoder import get_rel_pos


def rel_tables(blk: Any, tokens: int, dtype: torch.dtype) -> Rel:  # noqa: ANN401 - upstream Block
    """The block's relative-position tables `Rh`, `Rw` and `onehot_keys` (window, or `tokens x tokens` if global)."""
    a, side = blk.attn, int(blk.window_size) or tokens
    with torch.no_grad():
        rh = get_rel_pos(side, side, a.rel_pos_h).to(dtype)
        rw = get_rel_pos(side, side, a.rel_pos_w).to(dtype)
    return rh, rw, onehot_keys(side, side, a.rel_pos_h.device, dtype)


def encode(enc: Any, x: torch.Tensor, rel: list[Rel]) -> torch.Tensor:  # noqa: ANN401 - upstream ImageEncoderViT
    """Upstream `ImageEncoderViT.forward` in the encoder's dtype: `[B, 3, S, S]` -> float32 `[B, 256, S/16, S/16]`.

    `rel`: per block, `rel_tables` for its window (the input is always the padded square, so they are fixed).
    """
    return _encode(enc, x, rel, early=False)[0]


def encode_early(enc: Any, x: torch.Tensor, rel: list[Rel]) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - upstream ImageEncoderViT
    """`encode`, plus the first global-attention block's output `[B, S/16, S/16, C]` in the encoder's dtype.

    HQ-SAM's `ImageEncoderViT.forward` returns every global block's output; its HQ decoder reads only the first
    (`interm_embeddings[0]`).
    """
    y, early = _encode(enc, x, rel, early=True)
    if early is None:
        msg = "HQ-SAM needs a global-attention block (its early feature)"
        raise ValueError(msg)
    return y, early


def _encode(enc: Any, x: torch.Tensor, rel: list[Rel], *, early: bool) -> tuple[torch.Tensor, torch.Tensor | None]:  # noqa: ANN401 - upstream ImageEncoderViT
    first = None
    x = enc.patch_embed(x.to(enc.pos_embed.dtype))
    x = x + enc.pos_embed
    for blk, r in zip(enc.blocks, rel, strict=True):
        shortcut = x
        y = blk.norm1(x)
        if blk.window_size > 0:
            hw = (y.shape[1], y.shape[2])
            y, pad_hw = window_partition(y, blk.window_size)
            y = window_unpartition(attention(blk, y, r), blk.window_size, pad_hw, hw)
        else:
            y = attention(blk, y, r)
        x = shortcut + y
        x = x + blk.mlp(blk.norm2(x))
        if early and first is None and blk.window_size == 0:
            first = x
    n = enc.neck  # conv 1x1, LayerNorm2d, conv 3x3, LayerNorm2d
    y = F.linear(x, n[0].weight.flatten(1))
    y = F.layer_norm(y, (y.shape[-1],), n[1].weight, n[1].bias, n[1].eps)
    y = n[2](y.permute(0, 3, 1, 2))
    y = F.layer_norm(y.permute(0, 2, 3, 1), (y.shape[1],), n[3].weight, n[3].bias, n[3].eps)
    return y.float().permute(0, 3, 1, 2).contiguous(), first
