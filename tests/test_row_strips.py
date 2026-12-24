"""`row_strips`: a block of convolutions in strips of rows gives the output of one call."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from fastforks.shared.row_strips import row_strips


@pytest.mark.parametrize("height", [18, 33, 40, 41])  # one call; strips with a short / one-row last one
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("nd", [2, 3])
def test_row_strips_match_one_call(nd: int, stride: int, height: int) -> None:
    torch.manual_seed(0)
    conv = nn.Conv2d if nd == 2 else nn.Conv3d
    steps = (stride, *(1,) * (nd - 1))
    net = nn.Sequential(conv(3, 8, 3, padding=1), nn.ReLU(), conv(8, 4, 3, padding=1, stride=steps)).double().eval()
    x, y = (torch.randn(2, 3, height, *(9, 5)[: nd - 1], dtype=torch.float64) for _ in range(2))
    calls = []

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        calls.append(a.shape[2])
        return net(a * b)

    with torch.no_grad():
        got, want = row_strips(fn, [x, y], 10, 4, stride), net(x * y)
    assert len(calls) == (1 if height == 18 else -(-height // 10))
    assert max(calls) <= 18
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
