"""RT-MonSter++'s kernels against its PyTorch path: local volume, lookups, warped feature error, monocular input."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import monster_gwc
from fastforks.stereo.models.rt_monster_plusplus.net.geometry import Combined_Geo_Encoding_Volume
from fastforks.stereo.models.rt_monster_plusplus.net.inference import _flaws, _lookup
from fastforks.stereo.models.rt_monster_plusplus.net.monster import get_cur_disp_range_samples
from fastforks.stereo.models.rt_monster_plusplus.net.submodule import build_gwc_volume_selective


def _maps(n: int, b: int, c: int, h: int, w: int) -> list[torch.Tensor]:
    torch.manual_seed(0)
    layout = torch.channels_last
    return [torch.randn(b, c, h, w, device="cuda").half().contiguous(memory_format=layout) for _ in range(n)]


@pytest.mark.gpu
@pytest.mark.parametrize(("depth", "step"), [(15, 2), (13, 1)])
def test_local_volume_matches_torch(depth: int, step: int) -> None:
    """The samples and the volume of the PyTorch path: disparities beyond both borders, right images' edge columns."""
    b, h, w = 2, 13, 29
    left, right = _maps(2, b, 96, h, w)
    disp = torch.rand(b, 1, h, w, device="cuda") * (w + 8) - 4
    samples = get_cur_disp_range_samples(disp[:, 0], depth, step, (b, h, w))
    expected = build_gwc_volume_selective(left.float(), right.float(), samples, depth, 8)
    actual = monster_gwc.local_volume(left, right, disp, depth, step)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(actual.float(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(("radius", "depth", "local"), [(2, 12, False), (2, 15, True), (4, 13, True), (4, 24, False)])
def test_lookup_matches_torch(radius: int, depth: int, *, local: bool) -> None:
    """`_lookup` in the volume and the all-pairs correlation, zero-padded to 8 channels, with room behind."""
    b, h, w = 2, 5, 31
    left, right = _maps(2, b, 96, h, w)
    volume = torch.randn(b, 8, depth, h, w, device="cuda").half().contiguous(memory_format=torch.channels_last_3d)
    disp = torch.rand(b, 1, h, w, device="cuda") * (w + 8) - 4
    disp[:, :, 0, :3] = torch.tensor([0.0, 3.0, float(w - 1)], device="cuda")
    geo = Combined_Geo_Encoding_Volume(left, right, volume.float(), radius=radius)
    coords = torch.arange(w, device="cuda", dtype=torch.float32).reshape(1, 1, w, 1).expand(b, h, w, 1)
    expected = _lookup(geo, disp, coords, depth if local else None)
    actual = monster_gwc.lookup(volume, left, right, disp, radius, room=16, local=local)
    k = expected.shape[1]
    torch.testing.assert_close(actual[:, :k].float(), expected, rtol=1e-3, atol=5e-3)
    assert actual.shape[1] == -(-k // 8) * 8 + 16
    assert not actual[:, k:-16].any()


@pytest.mark.gpu
def test_kernels_refuse_other_layouts() -> None:
    left, right = _maps(2, 1, 96, 4, 6)
    disp = torch.zeros(1, 1, 4, 6, device="cuda")
    with pytest.raises(ValueError, match="channels-last"):
        monster_gwc.local_volume(left.contiguous(), right, disp, 13, 1)
    with pytest.raises(ValueError, match="no lookup of radius 3"):
        monster_gwc.lookup(monster_gwc.local_volume(left, right, disp, 13, 1), left, right, disp, 3, local=True)


@pytest.mark.gpu
@pytest.mark.parametrize("pads", [(0, 0, 0, 0), (3, 4, 5, 6)])
def test_mono_input_matches_torch(pads: tuple[int, int, int, int]) -> None:
    """The padding, both resizes and the normalisation of `Monster.infer_mono`."""
    h, w = 96 - pads[2] - pads[3], 128 - pads[0] - pads[1]
    left, right = torch.rand(2, 2, 3, h, w, device="cuda").unbind()
    x = F.interpolate(
        F.pad(torch.cat((left, right)), pads, mode="replicate"), (64, 64), mode="bilinear", align_corners=True
    )
    mean, std = torch.tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]], device="cuda")[..., None, None]
    expected = F.interpolate((x - mean) / std, scale_factor=14 / 16, mode="bilinear", align_corners=True)
    actual = monster_gwc.mono_input(left, right, pads)
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=2e-3)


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
