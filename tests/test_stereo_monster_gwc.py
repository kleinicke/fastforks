"""Selective RT-MonSter++ stereo warps, including the upstream grid convention and zero border; the warped feature
error (`warp_sub`) against the PyTorch `warp` - left."""

from types import SimpleNamespace

import pytest
import torch

from fastforks.kernels import monster_gwc
from fastforks.stereo.models.rt_monster_plusplus.net.inference import _flaws, _lookup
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


@pytest.mark.parametrize("ndisps", [None, 8])
def test_lookup_in_fp16_matches_fp32_cast(ndisps) -> None:
    """`_lookup(..., dtype=fp16)` (the kernels/portable fp16 path) writes the fp32 lookup rounded to fp16."""
    torch.manual_seed(0)
    b, h, w, r, c = 1, 5, 11, 2, 3
    geo = SimpleNamespace(
        radius=r, geo_volume=torch.randn(b * h * w, c, 1, ndisps or w), init_corr=torch.randn(b * h * w, 1, 1, w)
    )
    disp = torch.rand(b, 1, h, w) * (w - 1)
    coords = torch.arange(w, dtype=torch.float32).reshape(1, 1, w, 1).expand(b, h, w, 1)
    ref = _lookup(geo, disp, coords, ndisps)
    out = _lookup(geo, disp, coords, ndisps, torch.float16)
    assert out.dtype == torch.float16
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, ref.half())


@pytest.mark.gpu
@pytest.mark.parametrize(("batch", "channels", "h", "w"), [(1, 96, 13, 29), (2, 48, 7, 33), (1, 8, 2, 2)])
def test_warp_sub_matches_torch(batch: int, channels: int, h: int, w: int) -> None:
    """One fp16 channels-last pass = the fp32 border-padded `warp` minus left, rounded to fp16 (also into a slice)."""
    torch.manual_seed(0)
    left = torch.randn(batch, channels, h, w, device="cuda", dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    right = torch.randn_like(left)
    disp = torch.rand(batch, 1, h, w, device="cuda") * (w + 8) - 4  # out of range on both sides
    disp[:, :, 0, :2] = torch.tensor([0.0, float(w - 1)], device="cuda")
    expected = _flaws(right, left, [disp])[0]
    actual = monster_gwc.warp_sub(right, left, disp)
    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    buf = torch.zeros(batch, channels + 16, h, w, device="cuda", dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    monster_gwc.warp_sub(right, left, disp, buf, 8)
    assert torch.equal(buf[:, 8 : 8 + channels], actual)
    assert buf[:, :8].count_nonzero().item() == buf[:, 8 + channels :].count_nonzero().item() == 0
    assert monster_gwc.warp_sub(right.contiguous(), left.contiguous(), disp) is None  # NCHW: caller's PyTorch path
