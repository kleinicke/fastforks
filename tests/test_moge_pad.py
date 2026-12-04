"""The MoGe NHWC replicate pad is bit-identical to `F.pad(mode="replicate")` (also for 1-pixel axes)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.depth.models.moge.model import _pad


@pytest.mark.parametrize("shape", [(1, 5, 7, 3), (2, 1, 6, 4), (1, 6, 1, 4), (1, 1, 1, 2), (1, 2, 2, 8)])
@pytest.mark.parametrize("relu", [True, False])
def test_pad_matches_replicate(shape: tuple[int, int, int, int], *, relu: bool) -> None:
    x = torch.randn(shape).half()
    ref = F.pad((x.clamp_min(0) if relu else x).permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    assert torch.equal(_pad(x, relu=relu), ref)
