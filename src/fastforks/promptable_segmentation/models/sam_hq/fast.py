"""HQ-SAM input handling, the portable image-encoder forward and the prompt decode (SAM's, plus the HQ pieces).

- input: upstream `ResizeLongestSide` (PIL bilinear on uint8, longest side `image_size`), normalise, zero-pad
  bottom-right to a square. On the CPU PIL itself resizes (bit-exact); on CUDA `pil_bilinear` (separable antialiased
  passes with uint8 rounding in between, like PIL; <= 0.1 % of pixels differ by 1 LSB).
- encoder: same maths as upstream `ImageEncoderViT.forward`, which in HQ-SAM also returns the output of every
  global-attention block; the HQ decoder reads only the first, so `encode` returns that one. The attention with the
  decomposed relative-position bias `rel_h[q, kh] + rel_w[q, kw]` runs through SDPA by folding the bias into an
  augmented dot product (`q' = [q * scale, rel_h, rel_w]`, `k' = [k, onehot(kh), onehot(kw)]`, padded to a multiple
  of 8; `v` zero-padded to the same head dim so the flash kernel takes it), never materialising the N x N attention
  matrix; without flash (Windows) the blocks run SDPA with a chunked dense bias mask instead
  (`shared.sam_attention`: faster than cuDNN or the efficient backend on the augmented form). The neck's
  `LayerNorm2d`s run channels-last through `F.layer_norm` (float32 statistics for float16).
- HQ features: `MaskDecoderHQ.forward` computes `embedding_encoder(image_embeddings) + compress_vit_feat(early ViT
  feature)` on every prompt call although it depends on the image only; `hq_features` computes it once per image.
- decode: upstream `PromptEncoder.forward` + `MaskDecoderHQ.predict_masks` (`decode`) and the mask choice of
  `MaskDecoderHQ.forward` with `hq_token_only=False` (`select`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks.shared.sam_attention import Rel, attention, onehot_keys, window_partition, window_unpartition
from fastforks.shared.sam_prompt import embed_points

from .net.image_encoder import get_rel_pos

if TYPE_CHECKING:
    from fastforks.shared.sam_prompt.net.prompt_encoder import PromptEncoder

    from .net.mask_decoder_hq import MaskDecoderHQ


def rel_tables(blk: Any, tokens: int, dtype: torch.dtype) -> Rel:  # noqa: ANN401 - upstream Block
    """The block's relative-position tables `Rh`, `Rw` and `onehot_keys` (window, or `tokens x tokens` if global)."""
    a, side = blk.attn, int(blk.window_size) or tokens
    with torch.no_grad():
        rh = get_rel_pos(side, side, a.rel_pos_h).to(dtype)
        rw = get_rel_pos(side, side, a.rel_pos_w).to(dtype)
    return rh, rw, onehot_keys(side, side, a.rel_pos_h.device, dtype)


def encode(enc: Any, x: torch.Tensor, rel: list[Rel]) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - upstream ImageEncoderViT
    """Upstream `ImageEncoderViT.forward` in the encoder's dtype: `[B, 3, S, S]` -> the embedding and the early feature.

    Returns float32 `[B, 256, S/16, S/16]` and the first global-attention block's output `[B, S/16, S/16, C]` in the
    encoder's dtype (upstream `interm_embeddings[0]`). `rel`: per block, `rel_tables` for its window (the input is
    always the padded square, so they are fixed).
    """
    x = enc.patch_embed(x.to(enc.pos_embed.dtype))
    x = x + enc.pos_embed
    early = None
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
        if early is None and blk.window_size == 0:
            early = x
    if early is None:
        msg = "HQ-SAM needs a global-attention block (its early feature)"
        raise ValueError(msg)
    n = enc.neck  # conv 1x1, LayerNorm2d, conv 3x3, LayerNorm2d
    y = F.linear(x, n[0].weight.flatten(1))
    y = F.layer_norm(y, (y.shape[-1],), n[1].weight, n[1].bias, n[1].eps)
    y = n[2](y.permute(0, 3, 1, 2))
    y = F.layer_norm(y.permute(0, 2, 3, 1), (y.shape[1],), n[3].weight, n[3].bias, n[3].eps)
    return y.float().permute(0, 3, 1, 2).contiguous(), early


def hq_features(dec: MaskDecoderHQ, embedding: torch.Tensor, early: torch.Tensor) -> torch.Tensor:
    """The image's HQ feature `[1, 32, 4 * h, 4 * w]` float32 (upstream `MaskDecoderHQ.forward`, its first two lines).

    `embedding`: float32 `[1, 256, h, w]`; `early`: the first global block's output `[1, h, w, C]` (any float dtype).
    """
    vit = early.permute(0, 3, 1, 2).float()
    return dec.embedding_encoder(embedding) + dec.compress_vit_feat(vit)


def decode(  # noqa: PLR0913 - one argument per prompt kind
    pe: PromptEncoder,
    decoder: MaskDecoderHQ,
    embedding: torch.Tensor,
    hq: torch.Tensor,
    *,
    points: torch.Tensor | None,
    labels: torch.Tensor | None,
    boxes: torch.Tensor | None,
    masks: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `PromptEncoder.forward` + `MaskDecoderHQ.predict_masks`: masks `[P, 5, h, w]` and scores `[P, 4]`.

    Prompts in the `image_size` frame. Mask 0 is SAM's single-mask output, 1-3 its multimask output, 4 the HQ mask;
    the scores are SAM's four. `hq`: `hq_features` of the image.
    """
    parts = []
    if points is not None and labels is not None:
        parts.append(embed_points(pe, points, labels, pad=boxes is None))
    if boxes is not None:
        parts.append(pe._embed_boxes(boxes))  # noqa: SLF001 - upstream's own forward calls it
    n = len(parts[0]) if parts else 1 if masks is None else len(masks)
    sparse = torch.cat(parts, dim=1) if parts else embedding.new_empty((n, 0, pe.embed_dim))
    if masks is None:
        dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(n, -1, *pe.image_embedding_size)
    else:
        dense = pe._embed_masks(masks)  # noqa: SLF001 - upstream's own forward calls it
    return decoder.predict_masks(
        image_embeddings=embedding,
        image_pe=pe.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        hq_features=hq,
    )


def select(masks: torch.Tensor, iou: torch.Tensor, *, multimask: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `MaskDecoderHQ.forward`'s output choice (`hq_token_only=False`): `[P, 1, h, w]` logits, `[P, 1]`.

    SAM's mask (with `multimask` the best-scored of its three candidates, else the single-mask output) plus the HQ
    mask; the score is SAM's for the chosen mask.
    """
    hq = masks[:, -1:]
    if not multimask:
        return masks[:, :1] + hq, iou[:, :1]
    best, index = iou[:, 1:].max(dim=1)
    rows = torch.arange(len(masks), device=masks.device)
    return masks[:, 1:-1][rows, index].unsqueeze(1) + hq, best.unsqueeze(1)
