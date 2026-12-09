"""HQ-SAM input handling, the portable image-encoder forward and the prompt decode (SAM's, plus the HQ pieces).

- input: upstream `ResizeLongestSide` (PIL bilinear on uint8, longest side `image_size`), normalise, zero-pad
  bottom-right to a square. On the CPU PIL itself resizes (bit-exact); on CUDA `pil_bilinear` (separable antialiased
  passes with uint8 rounding in between, like PIL; <= 0.1 % of pixels differ by 1 LSB).
- encoder: SAM's (`sam.fast.encode_early`; the model imports it): HQ-SAM's `ImageEncoderViT.forward` also returns
  the output of every global-attention block; the HQ decoder reads only the first, so the shared forward returns it.
- HQ features: `MaskDecoderHQ.forward` computes `embedding_encoder(image_embeddings) + compress_vit_feat(early ViT
  feature)` on every prompt call although it depends on the image only; `hq_features` computes it once per image.
- decode: upstream `PromptEncoder.forward` + `MaskDecoderHQ.predict_masks` (`decode`) and the mask choice of
  `MaskDecoderHQ.forward` with `hq_token_only=False` (`select`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks.shared.sam_prompt import embed_points

if TYPE_CHECKING:
    from fastforks.shared.sam_prompt.net.prompt_encoder import PromptEncoder

    from .net.mask_decoder_hq import MaskDecoderHQ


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
