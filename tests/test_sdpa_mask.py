"""`layout.sdpa_mask`: an attention bias as a 16-aligned view, the same values and the same SDPA output."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import layout


def test_sdpa_mask_cpu_unchanged() -> None:
    mask = torch.randn(4, 49, 49)
    assert layout.sdpa_mask(mask) is mask


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("tokens", [49, 64, 196])
def test_sdpa_mask_cuda_exact(tokens: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = torch.randn(3, 8, 4, tokens, 32, device="cuda", generator=g).half()
    mask = torch.randn(4, tokens, tokens, device="cuda", generator=g).half()
    aligned = layout.sdpa_mask(mask)
    assert torch.equal(aligned, mask)
    assert aligned.stride(-2) % 16 == 0
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.equal(F.scaled_dot_product_attention(q, k, v, attn_mask=aligned), ref)
