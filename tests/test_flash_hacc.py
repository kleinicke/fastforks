"""flash_hacc: fp16-accumulate flash attention agrees with SDPA (head dims 64 and zero-padded 40, ragged lengths)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import flash_hacc

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("d", [64, 40])
@pytest.mark.parametrize(("nq", "nk"), [(1000, 1000), (333, 77)])
@pytest.mark.parametrize("tiles", [1, 2])
def test_matches_sdpa(d: int, nq: int, nk: int, tiles: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + nq)
    h = 3
    qkv = [torch.randn(1, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for n in (nq, nk, nk)]
    try:
        o = flash_hacc.attention(*qkv, tiles=tiles)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = F.scaled_dot_product_attention(*qkv)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


@pytest.mark.parametrize(("kh", "kw"), [(17, 24), (8, 10)])
@pytest.mark.parametrize("tiles", [1, 2])
def test_rel_pos_matches_dense_bias(kh: int, kw: int, tiles: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(kh * kw)
    b, h, d, n = 1, 3, 64, kh * kw
    q, k, v = (torch.randn(b, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for _ in range(3))
    rel_h = (torch.randn(b, h, n, kh, device="cuda", generator=g) * 0.5).half()
    rel_w = (torch.randn(b, h, n, kw, device="cuda", generator=g) * 0.5).half()
    try:
        o = flash_hacc.attention_rp(q, k, v, rel_h, rel_w, kw, tiles=tiles)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    keys = torch.arange(n, device="cuda")
    bias = rel_h[..., keys // kw] + rel_w[..., keys % kw]
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3
