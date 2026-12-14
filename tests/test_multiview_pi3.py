"""Pi3 decoder block streaming."""

from types import SimpleNamespace

import pytest
import torch

from fastforks._core.errors import OptionsError
from fastforks.multiview.models.pi3.model import Params, _net
from fastforks.shared.pi3.resize import network_size


@pytest.mark.parametrize(("device", "dtype"), [("cpu", "float16"), ("cuda", "float32")])
def test_stream_requires_cuda_fp16_before_build(device: str, dtype: str) -> None:
    ctx = SimpleNamespace(device=torch.device(device), dtype=dtype, params=Params(255000, stream=True))
    with pytest.raises(OptionsError, match="requires CUDA and float16"):
        _net(ctx)  # ty: ignore[invalid-argument-type] - no checkpoint access should occur


@pytest.mark.parametrize(("h", "w"), [(1, 9600), (9600, 1), (64, 64), (10, 4)])
@pytest.mark.parametrize("budget", [196, 784, 255000])
def test_patch_aligned_resolution_respects_the_pixel_budget(h: int, w: int, budget: int) -> None:
    hn, wn = network_size(h, w, budget)
    assert min(hn, wn) >= 14
    assert hn % 14 == wn % 14 == 0
    assert hn * wn <= budget
