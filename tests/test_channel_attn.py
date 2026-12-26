"""The `channel_attn` kernels: normalised q^T k per head over all tokens."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import channel_attn


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("heads", "d"), [(6, 10), (1, 48), (8, 48), (4, 64), (3, 30), (2, 2), (1, 16), (1, 96), (2, 70)]
)
@pytest.mark.parametrize(("b", "n"), [(1, 307), (2, 5000), (1, 70001), (3, 1), (1, 64)])
def test_matches_torch(heads: int, d: int, b: int, n: int) -> None:
    g = torch.Generator("cuda").manual_seed(n + d)
    c = heads * d
    wide = torch.randn(b, n, 3 * c + 8, device="cuda", generator=g).half() * 3 + 1  # padded rows
    for t in (wide[..., 8:], wide[..., 8:].contiguous()):
        q, k, _ = t.double().reshape(b, n, 3, heads, d).permute(2, 0, 3, 4, 1).unbind()
        want = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).mT
        got = channel_attn.scores(t, heads)
        assert got.shape == want.shape
        assert (got - want).abs().max() < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("heads", "d", "b", "n"), [(4, 32, 16, 144), (8, 32, 1, 36864), (3, 10, 2, 5000), (2, 70, 1, 1)]
)
def test_scaled_products(heads: int, d: int, b: int, n: int) -> None:
    t = torch.randn(b, n, 3 * heads * d, device="cuda", generator=torch.Generator("cuda").manual_seed(n)).half() * 3 + 1
    q, k, _ = t.double().reshape(b, n, 3, heads, d).permute(2, 0, 3, 4, 1).unbind()
    want = q @ k.mT * n**-0.5
    got = channel_attn.scores(t, heads, scale=n**-0.5)
    assert (got - want).abs().max() < 1e-5 * want.abs().max()


@pytest.mark.gpu
def test_a_zero_channel_scores_zero() -> None:
    t = torch.randn(1, 500, 3 * 32, device="cuda").half()
    t[..., 3] = 0
    out = channel_attn.scores(t, 2)
    assert not out[0, 0, 3].any()
    assert out.isfinite().all()


def test_other_tokens_do_not_fit() -> None:
    t = torch.zeros(1, 4, 96)
    assert not channel_attn.fits(t, 2)
    assert not channel_attn.fits(t.half(), 2)  # on the CPU
    with pytest.raises(ValueError, match="packed fp16"):
        channel_attn.scores(t, 2)
