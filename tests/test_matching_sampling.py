"""Balanced sampling from dense matches, including small and batched warps."""

import pytest
import torch

from fastforks._core.model import Backend
from fastforks.matching import _api as matching


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(("batch", "points"), [(0, 26), (1, 26), (1, 257), (1, 4097), (2, 4095), (2, 8192)])
def test_density_matches_full_reduction(device: str, batch: int, points: int) -> None:
    gen = torch.Generator(device=device).manual_seed(327)
    x = torch.rand(batch, points, 4, device=device, generator=gen) * 2 - 1
    source = x.half() if x.is_cuda else x
    step = max(1, points // matching._DENSITY_REFERENCES)
    expected = (-(torch.cdist(source, source[:, ::step]) ** 2) / (2 * 0.1**2)).exp().sum(-1) * step
    torch.testing.assert_close(matching._density(x), expected, rtol=0, atol=0)


def test_density_gradients() -> None:
    x = torch.rand(1, 64, 4, requires_grad=True)
    matching._density(x).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("visible", [1, 6, 25, None])
def test_few_candidates(device: str, visible: int | None) -> None:
    warp = torch.arange(64, device=device, dtype=torch.float32).reshape(2, 4, 8)
    certainty = None if visible is None else (torch.arange(32, device=device) < visible).float().view(4, 8)
    result = matching.MatchingResult(warp, certainty, "test", Backend("portable", device, "float32"))
    first, second = result.matches(n=7 if visible is not None else 2, seed=3)
    assert len(first) == (2 if visible is None else min(7, visible))
    idx = first[:, 1].long() * 8 + first[:, 0].long()
    assert len(torch.unique(idx)) == len(first)
    if visible is not None:
        assert (idx < visible).all()
    torch.testing.assert_close(second, warp.flatten(1).T[idx])
