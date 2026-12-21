"""HQ-SAM runs SAM's portable encoder (`sam.fast.encode_early`): same outputs as HQ-SAM's upstream forward.

Upstream HQ-SAM's `ImageEncoderViT.forward` returns the embedding and every global-attention block's output; its HQ
decoder reads the first. A tiny random encoder (CPU float32) checks both against SAM's shared forward.
"""

from __future__ import annotations

from functools import partial

import pytest
import torch

from fastforks.promptable_segmentation.models.sam.fast import encode, encode_early, rel_tables
from fastforks.promptable_segmentation.models.sam_hq.net.image_encoder import ImageEncoderViT

TOKENS = 6


def _encoder(global_attn: tuple[int, ...]) -> ImageEncoderViT:
    torch.manual_seed(0)
    enc = ImageEncoderViT(
        img_size=TOKENS * 16,
        embed_dim=32,
        depth=3,
        num_heads=2,
        out_chans=16,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),  # ty: ignore[invalid-argument-type] - upstream annotates a class, calls it
        use_rel_pos=True,
        rel_pos_zero_init=False,
        window_size=4,
        global_attn_indexes=global_attn,
    ).eval()
    with torch.no_grad():
        for p in enc.parameters():
            p.normal_(0, 0.2)
    return enc


def test_encode_early_matches_hq_upstream() -> None:
    enc = _encoder((1, 2))
    x = torch.randn(1, 3, TOKENS * 16, TOKENS * 16, generator=torch.Generator().manual_seed(1))
    rel = [rel_tables(b, TOKENS, torch.float32) for b in enc.blocks]
    with torch.no_grad():
        ref, interm = enc(x)
        got, early = encode_early(enc, x, rel)
        plain = encode(enc, x, rel)
    torch.testing.assert_close(early, interm[0], rtol=1e-5, atol=1e-5)  # SDPA vs upstream's explicit attention
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(plain, got, rtol=0, atol=0)


def test_encode_early_needs_a_global_block() -> None:
    enc = _encoder(())
    rel = [rel_tables(b, TOKENS, torch.float32) for b in enc.blocks]
    with torch.no_grad(), pytest.raises(ValueError, match="global-attention block"):
        encode_early(enc, torch.zeros(1, 3, TOKENS * 16, TOKENS * 16), rel)
