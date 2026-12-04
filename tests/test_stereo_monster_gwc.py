"""Selective RT-MonSter++ stereo warps, including the upstream grid convention and zero border."""

import pytest
import torch

from fastforks.kernels import monster_gwc
from fastforks.stereo.models.rt_monster_plusplus.net.submodule import build_gwc_volume_selective


@pytest.mark.gpu
@pytest.mark.parametrize(("batch", "channels", "groups"), [(1, 32, 8), (2, 96, 8)])
def test_selective_groupwise_volume(batch: int, channels: int, groups: int) -> None:
    depth, h, w = 9, 13, 29
    left = torch.randn(batch, channels, h, w, device="cuda", dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    right = torch.randn_like(left)
    samples = torch.randn(batch, depth, h, w, device="cuda") * 5
    samples[:, 0] = 0
    samples[:, 1] = w
    actual = monster_gwc.volume(left, right, samples, depth, groups)
    expected = build_gwc_volume_selective(left.float(), right.float(), samples, depth, groups).half()
    torch.testing.assert_close(actual, expected)
    assert actual[:, :, 1].count_nonzero().item() == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("batch", "channels", "groups", "h", "w"), [(1, 96, 8, 13, 29), (2, 32, 8, 7, 33), (1, 64, 2, 5, 17)]
)
def test_selective_channels_last_matches_nchw(batch: int, channels: int, groups: int, h: int, w: int) -> None:
    """The 8-byte channels-last reads (`selective_cl`) give the same bits as the NCHW kernel (`selective_px`)."""
    depth = 9
    left = torch.randn(batch, channels, h, w, device="cuda", dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    right = torch.randn_like(left)
    samples = torch.rand(batch, depth, h, w, device="cuda") * (w + 4) - 2  # edges, out of range and past x
    samples[:, 0, 0, 0] = float("nan")
    samples[:, 1, 0, 1] = float("inf")
    cl = monster_gwc.volume(left, right, samples, depth, groups)
    nchw = monster_gwc.volume(left.contiguous(), right.contiguous(), samples, depth, groups)
    assert torch.equal(cl, nchw)
