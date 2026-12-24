"""The `patch_fill` kernel: Any2Full's hole filling of small maps in one launch."""

from __future__ import annotations

import pytest
import torch

from fastforks.depth.models.any2full.net import DepthEmbed
from fastforks.kernels import patch_fill


@pytest.mark.gpu
@pytest.mark.parametrize("g", [1, 3, 7, 14])
@pytest.mark.parametrize("share", [0.0, 0.02, 0.5, 1.0])
def test_matches_torch(g: int, share: float) -> None:
    gen = torch.Generator("cuda").manual_seed(g)
    heat = torch.rand(300, 1, g, g, device="cuda", generator=gen)
    valid = torch.rand(300, 1, g, g, device="cuda", generator=gen) < share
    for steps in (g - 1, g // 2):
        got = patch_fill.fill(heat, valid, steps)
        torch.testing.assert_close(got, DepthEmbed.fill(heat, valid, steps), rtol=1e-6 * g, atol=0)


@pytest.mark.gpu
def test_empty_and_other_inputs() -> None:
    heat = torch.zeros(0, 1, 7, 7, device="cuda")
    assert patch_fill.fill(heat, heat > 0, 6).shape == heat.shape
    for x in (torch.zeros(2, 1, 15, 15), torch.zeros(2, 7, 7), torch.zeros(2, 1, 7, 7).half()):
        with pytest.raises(ValueError, match="Expected"):
            patch_fill.fill(x.cuda(), x.cuda() > 0, 6)
