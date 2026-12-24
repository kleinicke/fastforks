"""TAPIR's mixer block on our kernels."""

from __future__ import annotations

import pytest
import torch

from fastforks.kernels.locotrack_sample import map_points
from fastforks.tracking.models.tapir.model import _block
from fastforks.tracking.models.tapir.net.tapir import PIPsConvBlock


@pytest.mark.gpu
@pytest.mark.parametrize("frames", [1, 2, 9])
def test_mixer_block_matches_float32(frames: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    m = PIPsConvBlock(64).cuda()
    x = torch.randn(5, frames, 64, device="cuda").half()
    with torch.inference_mode():
        got, want = _block(m)(x), m(x.float())
    assert got.dtype is torch.float16
    torch.testing.assert_close(got.float(), want, rtol=0, atol=4e-3)  # two roundings to fp16 at |x| < 8


@pytest.mark.gpu
def test_map_points_is_grid_sample() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    maps = torch.randn(5, 7, 9, device="cuda").half()
    grid = torch.rand(5, 200, 2, device="cuda") * 3 - 1.5  # also outside
    want = torch.nn.functional.grid_sample(maps[:, None].float(), grid[:, None], align_corners=False)[:, 0, 0]
    torch.testing.assert_close(map_points(maps, grid).float(), want, rtol=0, atol=2e-3)
