"""Swin2SR: the card's variants, the folded cosine attention against the vendored upstream network, `load(path)`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import restoration
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks.restoration._api import _checkpoint_family
from fastforks.restoration.models.swin2sr.net import Swin2SR

if TYPE_CHECKING:
    from pathlib import Path

VARIANTS = {"swin2sr-x4": 4, "swin2sr-x2": 2, "swin2sr-x4-real": 4}


def _cards() -> dict:
    return {v.id: (c, v) for c, v in registry.cards("restoration").values() if c.family == "swin2sr"}


def test_card_variants() -> None:
    cards = _cards()
    assert sorted(cards) == sorted(VARIANTS)
    for vid, scale in VARIANTS.items():
        card, variant = cards[vid]
        assert {**card.params, **variant.params}["scale"] == scale, vid


def _small(upsampler: str) -> torch.nn.Module:
    scale = 2 if upsampler == "pixelshuffle" else 4  # nearest+conv: x4 only
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.meshgrid", UserWarning)
        net = Swin2SR(upscale=scale, img_size=16, window_size=8, img_range=1.0, depths=[2, 2], embed_dim=24,
                      num_heads=[2, 2], mlp_ratio=2, upsampler=upsampler, resi_connection="1conv").eval()  # fmt: skip
    for name, p in net.named_parameters():  # trained-like q / v biases and logit scales (init: zeros, log 10)
        if name.endswith(("q_bias", "v_bias", "logit_scale")):
            p.data.add_(torch.randn_like(p) * 0.5)
    return net


@pytest.mark.parametrize("upsampler", ["pixelshuffle", "nearest+conv"])
def test_load_file_matches_vendored_upstream(tmp_path: Path, upsampler: str) -> None:
    """`load(path)` finds the family; padding, the precomputed bias and the SDPA cosine attention match upstream."""
    net = _small(upsampler)
    torch.save(net.state_dict(), tmp_path / "w.pth")
    assert _checkpoint_family(tmp_path / "w.pth") == "swin2sr"
    m = restoration.load(tmp_path / "w.pth", mode="portable", device="cpu", dtype="float32")
    assert m.variant.id == ("swin2sr-x2" if upsampler == "pixelshuffle" else "swin2sr-x4-real")
    h, w = 13, 21
    img = synthetic_image(h, w, torch.device("cpu"))
    x = torch.cat([img, img.flip(2)], 2)[:, :, :16]  # main_test_swin2sr.py: to (size // 8 + 1) * 8
    x = torch.cat([x, x.flip(3)], 3)[:, :, :, :24]
    padded, region = m._runner.pad(img)
    assert torch.equal(padded, x)
    assert (region.top, region.left, region.height, region.width) == (0, 0, h, w)
    with torch.inference_mode():
        want = net(x)  # upstream: cpb MLP + gather per call, CPU masks per size, matmul + softmax attention
        raw = m._runner(x)["image"]
        sixteen = m._runner(x[:, :, :16, :16])["image"]  # the training size: the stored masks
        want16 = net(x[:, :, :16, :16])
    torch.testing.assert_close(raw, want, rtol=1e-4, atol=1e-4 * float(want.abs().max()))
    torch.testing.assert_close(sixteen, want16, rtol=1e-4, atol=1e-4 * float(want16.abs().max()))


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:torch.meshgrid")
@pytest.mark.parametrize(("dim", "heads", "shift"), [(180, 6, 0), (180, 6, 4), (60, 6, 4)])
def test_token_attention_matches_cosine_window_path(
    dim: int, heads: int, shift: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cosine attention on the raster tokens (q / k normalised by `qk_cosine`) = the kernels runner's window path.

    The res-post-norm wiring is checked exactly with a zero residual: the norm divides by the attention output's own
    spread, so it scales any fp16 difference of the attention up (dim 60: 4 ulps -> 0.03).
    """
    from fastforks._optimize import conv_ops  # noqa: PLC0415
    from fastforks.kernels.shift_windows import rearrange, reverse_residual  # noqa: PLC0415
    from fastforks.restoration.models.swin2sr import model  # noqa: PLC0415
    from fastforks.restoration.models.swin2sr.net.network_swin2sr import SwinTransformerBlock  # noqa: PLC0415
    from fastforks.shared.swin_sr import shift_mask, token_attention, window_attention  # noqa: PLC0415

    # the GEMM and its tile follow the row count and round differently: the bands and the one pass get the same one
    for name, value in (("_LINEAR_MIN", 0), ("_PAIR_MIN", (0, 0)), ("tile", lambda *_a, **_k: 0)):
        monkeypatch.setattr(conv_ops, name, value)
    torch.manual_seed(0)
    window, (h, w) = 8, (16, 24)
    block = SwinTransformerBlock(dim, (h, w), heads, window_size=window, shift_size=shift)
    attn = block.attn
    with torch.no_grad():  # per-head scales and a position bias away from their init
        attn.logit_scale.uniform_(0.5, 4.0)
        for p in attn.cpb_mlp.parameters():
            p.normal_(0, 0.5)
    model._fold(attn)
    block.half().cuda()
    assert token_attention.attach(block)
    x = torch.randn(2, h * w, dim, device="cuda", dtype=torch.float16)
    cosine = attn.get_buffer("cosine")
    mask = shift_mask(h, w, window, shift, x.device, dtype=x.dtype) if shift else None
    windows = rearrange(x, (h, w), window, shift)
    att = window_attention(
        windows,
        attn.qkv,
        attn.proj,
        heads=heads,
        scale=1.0,
        bias=attn.bias,
        mask=mask,
        cosine=cosine,
        qk_norm=model._qk_norm,
    )
    want = reverse_residual(att, x, None, (h, w), window=window, shift=shift)
    torch.testing.assert_close(token_attention.residual_attention(block, x, x, (h, w)), want, atol=2e-3, rtol=1e-3)
    zero = torch.zeros_like(x)
    plain = token_attention.residual_attention(block, x, zero, (h, w))
    post = token_attention.residual_attention(block, x, zero, (h, w), post_norm=block.norm1)
    assert torch.equal(post, block.norm1(plain))
    bare = token_attention.residual_attention(block, x, x, (h, w), post_norm=block.norm1, residual=False)
    assert torch.equal(bare, post)  # `x` left to the MLP kernel's fold
    with torch.inference_mode():  # large images: bands (`linear(out=)`, no autograd), one window row each
        one_pass = token_attention.residual_attention(block, x, x, (h, w))
        banded = token_attention._banded(block, x, x, (h, w), 1, torch.empty_like(x), None, None)
        plain = token_attention._banded(block, x, zero, (h, w), 1, torch.empty_like(x), None, None)
        post = token_attention._banded(block, x, zero, (h, w), 1, torch.empty_like(x), None, block.norm1)
        normed = block.norm1(plain)
    torch.testing.assert_close(banded, one_pass, atol=1e-3, rtol=1e-3)
    assert torch.equal(post, normed)
