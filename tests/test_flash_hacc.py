"""flash_hacc: fp16-accumulate flash attention agrees with SDPA (head dims 64, 40, 80, 72, 96, 56, padded 32; ragged).

The default kernels accumulate the scores in fp32: raw scores beyond the fp16 range (SD2.1 UNets: |q.k| ~ 3e5) must
stay exact, there and in every caller.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import flash_hacc

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("d", [64, 40, 80, 72, 96, 56, 32])
@pytest.mark.parametrize(("nq", "nk"), [(1000, 1000), (333, 77)])
@pytest.mark.parametrize("tiles", [1, 2])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_matches_sdpa(d: int, nq: int, nk: int, tiles: int, scores: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + nq)
    h = 3
    qkv = [torch.randn(1, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for n in (nq, nk, nk)]
    try:
        o = flash_hacc.attention(*qkv, tiles=tiles, fp16_scores=scores == "fp16")
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = F.scaled_dot_product_attention(*qkv)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


@pytest.mark.parametrize(("kh", "kw"), [(17, 24), (8, 10)])
@pytest.mark.parametrize("tiles", [1, 2])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_rel_pos_matches_dense_bias(kh: int, kw: int, tiles: int, scores: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(kh * kw)
    b, h, d, n = 1, 3, 64, kh * kw
    q, k, v = (torch.randn(b, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for _ in range(3))
    rel_h = (torch.randn(b, h, n, kh, device="cuda", generator=g) * 0.5).half()
    rel_w = (torch.randn(b, h, n, kw, device="cuda", generator=g) * 0.5).half()
    try:
        o = flash_hacc.attention_rp(q, k, v, rel_h, rel_w, kw, tiles=tiles, fp16_scores=scores == "fp16")
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    keys = torch.arange(n, device="cuda")
    bias = rel_h[..., keys // kw] + rel_w[..., keys % kw]
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


def _large_qkv(n: int, d: int) -> list[torch.Tensor]:
    """q, k with raw scores |q.k| up to ~1e5 (beyond fp16), as in SD2.1 UNets."""
    g = torch.Generator("cuda").manual_seed(n)
    q, k, v = (torch.randn(1, n, 2, d, device="cuda", generator=g).transpose(1, 2) for _ in range(3))
    return [(q * 60).half(), (k * 8).half(), v.half()]


@pytest.mark.parametrize("d", [64, 40, 80])
def test_large_scores_stay_exact(d: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    q, k, v = _large_qkv(700, d)
    try:
        o = flash_hacc.attention(q, k, v)
        orp = flash_hacc.attention_rp(
            *_large_qkv(700, 64),
            torch.zeros(1, 2, 700, 35, device="cuda").half(),
            torch.zeros(1, 2, 700, 20, device="cuda").half(),
            20,
        )
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert (o.float() - F.scaled_dot_product_attention(q, k, v).float()).abs().max().item() < 5e-3
    assert (orp.float() - F.scaled_dot_product_attention(*_large_qkv(700, 64)).float()).abs().max().item() < 5e-3


def test_sd2_self_attention_large_scores() -> None:
    """The SD2 fast path (flash from FLASH_MIN_TOKENS tokens) equals the module's own SDPA attention at SD2.1 scales."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.shared.sd2.net import fast, unet  # noqa: PLC0415 - GPU-only test

    torch.manual_seed(0)
    a = unet.Attention(320, 8).cuda().half()
    with torch.no_grad():
        a.to_q.weight.mul_(60)
        a.to_k.weight.mul_(8)
    x = torch.randn(2, fast.FLASH_MIN_TOKENS + 512, 320, device="cuda").half()
    try:
        with torch.inference_mode():
            o = fast.Fast.self_attention(SimpleNamespace(gemm=None), SimpleNamespace(attn1=a), x)
            o, ref = a.to_out[0](o), a(x)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert torch.isfinite(o).all()
    assert (o.float() - ref.float()).abs().max().item() < 2e-2 * ref.abs().max().item()
