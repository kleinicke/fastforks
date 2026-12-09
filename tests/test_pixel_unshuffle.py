"""`layout.pixel_unshuffle`: `F.pixel_unshuffle`'s values, channels-last for a channels-last input."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import layout


@pytest.mark.parametrize("r", [2, 4])
@pytest.mark.parametrize("fmt", ["nchw", "channels_last"])
def test_pixel_unshuffle_exact(r: int, fmt: str) -> None:
    channels_last = fmt == "channels_last"
    x = torch.randn(2, 6, 8 * r, 4 * r, generator=torch.Generator().manual_seed(r))
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    y = layout.pixel_unshuffle(x, r)
    assert torch.equal(y, F.pixel_unshuffle(x, r))
    assert y.is_contiguous(memory_format=torch.channels_last) == channels_last
