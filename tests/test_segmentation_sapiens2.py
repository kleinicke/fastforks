"""Sapiens2 segmentation pieces on a tiny random network (CPU, no weights): RoPE tables, rotation, KV heads, decoder."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from fastforks.segmentation.models.sapiens2.model import inorm_silu_
from fastforks.segmentation.models.sapiens2.net import EXTRA_TOKENS, Arch, Sapiens2, apply_rope, kv_heads, rope_tables
from fastforks.shared.sapiens import features

TINY = Arch(embed_dim=64, depth=18, num_heads=4, grid=(3, 2), deconv=(16, 8, 8, 4), convs=(4, 4), num_classes=5)


def test_kv_heads_full_at_the_edges() -> None:
    kv = [kv_heads(TINY, i) for i in range(TINY.depth)]
    assert kv == [4] * 8 + [2] * 2 + [4] * 8


def test_rope_tables_match_upstream_formula() -> None:
    """Upstream `RopePositionEmbedding` ("separate" coords, bf16): angles 2 pi c / period, halves tiled, ij order."""
    periods = torch.tensor([1.0, 3.0, 7.0, 20.0], dtype=torch.bfloat16)
    sin, cos = rope_tables(periods, 3, 2)
    assert sin.shape == cos.shape == (6, 16)
    assert sin.dtype == torch.bfloat16
    y, x = 1, 0  # token 2 (row-major): row 1, column 0
    cy, cx = 2 * (y + 0.5) / 3 - 1, 2 * (x + 0.5) / 2 - 1
    want = [2 * math.pi * c / p for c in (cy, cx) for p in periods.tolist()]
    torch.testing.assert_close(sin[2].float(), torch.tensor(want * 2).sin(), atol=2e-2, rtol=0)


def test_rope_keeps_extra_tokens_and_norms() -> None:
    x = torch.randn(2, 4, EXTRA_TOKENS + 6, 16)
    sin, cos = rope_tables(torch.linspace(1, 50, 4).to(torch.bfloat16), 3, 2)
    y = apply_rope(x, sin, cos)
    assert y.dtype == x.dtype
    torch.testing.assert_close(y[:, :, :EXTRA_TOKENS], x[:, :, :EXTRA_TOKENS].bfloat16().float())
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=0.05, rtol=0.02)  # a rotation, in bf16


def test_fused_instance_norm_silu() -> None:
    x = torch.randn(2, 8, 5, 7) * 3 + 1
    want = F.silu(F.instance_norm(x, eps=1e-5))
    torch.testing.assert_close(inorm_silu_(x.clone()), want, atol=1e-5, rtol=1e-5)


def test_network_shapes_and_state_dict_names() -> None:
    torch.manual_seed(0)
    net = Sapiens2(TINY).eval()
    torch.nn.init.normal_(net.backbone.rope_embed.periods, 10, 1)
    keys = set(net.state_dict())
    assert {"backbone.rope_embed.periods", "backbone.blocks.9.attn.gamma.weight", "decode_head.conv_seg.weight"} <= keys
    assert "decode_head.deconv_layers.3.weight" in keys  # Sequential indices 0, 3, ... as in upstream SegHead
    assert net.backbone.blocks[9].attn.wk.out_features == 32  # grouped KV heads: 2 of 4
    with torch.inference_mode():
        y = net(torch.randn(1, 3, 48, 32))
    assert y.shape == (1, 5, 48, 32)
    assert bool(torch.isfinite(y).all())


@torch.inference_mode()
def test_shared_features_keep_patch_order_and_drop_prefix() -> None:
    torch.manual_seed(322)
    net = Sapiens2(TINY).eval().backbone
    torch.nn.init.normal_(net.rope_embed.periods, 10, 1)
    torch.nn.init.normal_(net.storage_tokens)
    x = torch.randn(2, 3, 48, 32)
    rope = rope_tables(net.rope_embed.periods, *TINY.grid)
    actual = features(net, x, lambda block, t: block(t, rope))
    assert torch.equal(actual, net(x))
