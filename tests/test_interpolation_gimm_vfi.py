"""GIMM-VFI: the card's variants, the network on random weights, padding, the end times, export, the lookups."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks import interpolation
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks.interpolation.models.gimm_vfi import model as family
from fastforks.interpolation.models.gimm_vfi.model import (
    Params,
    _banded,
    _config,
    _hyponet,
    _interpolate,
    _sample,
    _VolumeCorr,
)
from fastforks.interpolation.models.gimm_vfi.net import GIMMVFI_R
from fastforks.interpolation.models.gimm_vfi.net.modules.fi_components import NewMultiFlowDecoder
from fastforks.interpolation.models.gimm_vfi.net.modules.softsplat import softsplat
from fastforks.kernels import gimm_splat

if TYPE_CHECKING:
    from pathlib import Path


def test_card_variants() -> None:
    cards = {v.id for c, v in registry.cards("interpolation").values() if c.family == "gimm_vfi"}
    assert cards == {"gimm-vfi-r", "gimm-vfi-r-p"}


@pytest.fixture(scope="module")
def net() -> GIMMVFI_R:
    torch.manual_seed(0)
    return GIMMVFI_R(_config()).eval()


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory, net: GIMMVFI_R) -> Path:
    """A checkpoint with random weights in upstream's layout (`{"epoch", "state_dict"}`)."""
    path = tmp_path_factory.mktemp("gimm") / "gimmvfi_r_arb.pt"
    torch.save({"epoch": 0, "state_dict": net.state_dict()}, path)
    return path


@pytest.mark.slow
def test_odd_size_is_padded_and_exports(weights: Path) -> None:
    model = interpolation.load("gimm-vfi-r", weights=weights, device="cpu")
    a, b = synthetic_pair(131, 157, torch.device("cpu"), shift=3)  # replicate padded to 160 x 160 (centred), cropped
    out = model(a, b).frame
    assert out.shape == (1, 3, 131, 157)
    assert torch.isfinite(out).all()
    with torch.inference_mode():
        exported = model.module()(a, b)
    torch.testing.assert_close(exported, out, rtol=0, atol=1e-5)
    torch.testing.assert_close(model(a, b, timestep=0.0).frame, a, rtol=0, atol=1e-6)  # the end times: the inputs
    torch.testing.assert_close(model(a, b, timestep=1.0).frame, b, rtol=0, atol=1e-6)


@pytest.mark.slow
def test_many_shares_raft_and_skips_endpoint_flows(weights: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = interpolation.load("gimm-vfi-r", weights=weights, device="cpu")
    a, b = synthetic_pair(131, 157, torch.device("cpu"))
    times = (1, 0.75, 0, 0.25, 1)
    expected = [model(a, b, timestep=t).frame for t in times]
    calls = []
    original = family._raft

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(family, "_raft", counted)
    ends = model.interpolate_many(a, b, timesteps=(1, 0, 1))
    assert not calls
    assert torch.equal(ends[1].frame, a)
    assert ends[0].frame.data_ptr() != ends[-1].frame.data_ptr()
    results = model.interpolate_many(a, b, timesteps=times)
    assert len(calls) == 2  # one forward and one backward
    for result, want in zip(results, expected, strict=True):
        torch.testing.assert_close(result.frame, want, atol=1e-5, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("flow_scale", [1.0, 0.5])
def test_forward_matches_upstream(net: GIMMVFI_R, flow_scale: float) -> None:
    """`_interpolate` (no host syncs, the time as a tensor) is the vendored upstream `forward` for one time."""
    size = round(128 / flow_scale), round(160 / flow_scale)  # the smallest size (1/64 correlation >= 2 px)
    a, b = synthetic_pair(*size, torch.device("cpu"), shift=4)
    xs = torch.stack((a, b), 2)
    with torch.inference_mode():
        coord = [(net.sample_coord_input(1, xs.shape[-2:], [0.3], device=xs.device, upsample_ratio=flow_scale), None)]
        want = net(xs, coord, t=[0.3 * torch.ones(1)], ds_factor=flow_scale)["imgt_pred"][0]
        got = _interpolate(
            net,
            a,
            b,
            torch.full((1,), 0.3),
            Params(iters=20, flow_scale=flow_scale, cuda_graphs=False),
            make=_VolumeCorr,
        )
    assert torch.isfinite(want).all()
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("b", [1, 2])
def test_hyponet_bias_epilogue_is_the_ones_column(net: GIMMVFI_R, b: int) -> None:
    """The kernels hyponet (`addmm` bias, `w0` and the output bias folded in) is upstream's `[hidden, 1] @ [W; b]`."""
    g = torch.Generator().manual_seed(0)
    channels = net.hyponet.params_dict["linear_wb0"].shape[0] - 4  # the first [W; b] rows: latent, (t, y, x), 1
    lat = torch.randn(b, channels, 12, 20, generator=g)
    coord = torch.rand(b, 24, 40, 3, generator=g) * 2 - 1
    with torch.inference_mode():
        want = _hyponet(net.hyponet, coord, lat, chunk=256)
        got = _hyponet(net.hyponet, coord, lat, chunk=256, bias_epilogue=True)
    assert got.shape == want.shape == (b, 24, 40, 2)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_half_volume_sampling_is_grid_sample() -> None:
    """The float16-volume lookup (gathered corners, float32 weights) is `grid_sample` on the same values."""
    torch.manual_seed(0)
    vol = torch.randn(6, 1, 11, 13).half()
    xy = torch.rand(6, 81, 2) * torch.tensor([16.0, 14.0]) - 1.5  # inside and outside the volume
    g = torch.stack((2 * xy[..., 0] / 12 - 1, 2 * xy[..., 1] / 10 - 1), -1)
    want = F.grid_sample(vol.float(), g[:, None], align_corners=True)[:, 0, 0]
    torch.testing.assert_close(_sample(vol, xy), want, rtol=0, atol=1e-5)
    torch.testing.assert_close(_sample(vol.float(), xy), want, rtol=0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_packed_splats_match_torch(dtype: torch.dtype) -> None:
    """Both branches keep their own divisor and handle strided inputs and invalid flow."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    left, right = (
        torch.randn(2, 16, 5, 14, device="cuda", dtype=dtype, generator=generator)[..., 1::2] for _ in range(2)
    )
    f01, f10 = (torch.randn(2, 2, 5, 7, device="cuda", generator=generator) * 2 for _ in range(2))
    m0, m1 = (torch.rand(2, 1, 5, 7, device="cuda", generator=generator) for _ in range(2))
    f01[0, 0, 0, 0] = torch.nan
    m1[0].zero_()
    time = torch.tensor([0.23, 0.81], device="cuda")[:, None, None, None]
    expected = torch.cat(
        (softsplat(left, f01 * time, m0, "linear-zeroeps"), softsplat(right, f10 * (1 - time), m1, "linear-zeroeps")),
        dim=1,
    )
    got = gimm_splat.pair((left, right), (f01, f10), (m0, m1), time)
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_reverse_volume_matches_independent_lookup(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    h, w = 16, 17
    gen = torch.Generator(device="cuda").manual_seed(5)
    f0, f1 = (torch.randn(1, 16, h, w, device="cuda", dtype=dtype, generator=gen) for _ in range(2))
    coords = torch.rand(1, 2, h, w, device="cuda", generator=gen) * 16
    monkeypatch.setattr(family, "_REVERSE_TILE_BYTES", 29 * h * w * f0.element_size())
    with torch.inference_mode():
        forward = _VolumeCorr(f0, f1)
        shared = forward.reverse()
        independent = _VolumeCorr(f1, f0)
        assert shared.pyramid[0].data_ptr() == forward.pyramid[0].data_ptr()
        torch.testing.assert_close(shared(coords), independent(coords), atol=2e-5, rtol=0)


def test_decoder_bands_are_one_pass() -> None:
    """Row bands of the decoder's `convblock` (its layout, few channels) are the one-pass result: `HALO` suffices."""
    torch.manual_seed(0)
    block = NewMultiFlowDecoder(16, 4).convblock.eval().double()  # float64: a halo of 16 rows is off by ~1e-12
    x = torch.randn(1, 49, 90, 12, dtype=torch.float64)
    with torch.inference_mode():
        torch.testing.assert_close(_banded(block, x, band_pixels=12 * 7), block(x), rtol=0, atol=1e-14)
