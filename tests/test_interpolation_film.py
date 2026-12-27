"""FILM: the card's variant, the forward against vendored upstream on random weights, padding, export."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from fastforks import interpolation
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks._core.errors import InputError
from fastforks.interpolation._api import _HALVINGS
from fastforks.interpolation.models.film import model as film
from fastforks.interpolation.models.film.model import _flow_pyramid, _Flows, _interpolate, _taps, _warp
from fastforks.interpolation.models.film.net import Interpolator, util

if TYPE_CHECKING:
    from pathlib import Path

# the card's level structure, narrow layers (fast on the CPU)
SMALL = {"filters": 4, "flow_convs": (3, 3, 3, 3), "flow_filters": (4, 4, 8, 8)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_export_warp_matches_eager(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    """Export's gather implementation agrees with the eager four-tap warp, including borders."""
    torch.manual_seed(3)
    image = torch.randn(2, 7, 5, 9, dtype=dtype)
    flow = 4 * torch.randn(2, 2, 5, 9)
    taps = _taps(flow, dtype, other=True)
    want = _warp(image, taps)
    monkeypatch.setattr(torch.compiler, "is_exporting", lambda: True)
    got = _warp(image, taps)
    torch.testing.assert_close(got, want, rtol=0, atol=0.002 if dtype == torch.float16 else 1e-6)


def test_card_variants() -> None:
    cards = {v.id for c, v in registry.cards("interpolation").values() if c.family == "film"}
    assert cards == {"film"}


@pytest.fixture(scope="module")
def net() -> Interpolator:
    torch.manual_seed(0)
    return Interpolator(**SMALL).eval()


@pytest.mark.parametrize("t", [0.5, 0.3])
def test_forward_matches_upstream(net: Interpolator, t: float) -> None:
    """`_interpolate` (both frames in one batch, float32 flows and warps) is the vendored upstream forward."""
    a, b = synthetic_pair(128, 192, torch.device("cpu"), shift=3)
    with torch.inference_mode():
        want = net(a, b, torch.full((1, 1), t))
        got = _interpolate(net, a, b, torch.full((1, 1, 1, 1), t))
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_flow_pyramid_matches_upstream_in_both_directions(net: Interpolator) -> None:
    torch.manual_seed(7)
    a, b = torch.rand(2, 2, 3, 64, 128).unbind()
    with torch.inference_mode():
        want = net.debug_forward(a, b, torch.full((2, 1), 0.3))
        features = net.extract(util.build_image_pyramid(torch.cat((a, b)), net.pyramid_levels))
        got = _flow_pyramid(_Flows(net.predict_flow), features)
    assert len(got) == net.pyramid_levels
    for direction, start in (("forward", 0), ("backward", 2)):
        expected = want[f"{direction}_flow_pyramid"]
        for level, flow in enumerate(expected):
            # the split first conv (`conv_f(f) + conv_o(other)`) adds in another order than upstream's `conv(cat)`:
            # float32 rounding relative to the flow (tens of pixels with random weights; 2 ulp off on GitHub's
            # torch 2.8 runner), torch.testing's float32 rtol (user-approved 2026-12-21)
            torch.testing.assert_close(got[level][start : start + 2], flow, rtol=1.3e-6, atol=1e-5)


def test_odd_size_is_padded_and_exports(tmp_path: Path) -> None:
    """The full-width card network with random weights (saved as the release's TorchScript archive)."""
    torch.manual_seed(0)
    path = tmp_path / "film-net-style-fp32.pt"
    torch.save(Interpolator().state_dict(), path)
    model = interpolation.load("film", weights=path, device="cpu")
    a, b = synthetic_pair(71, 101, torch.device("cpu"), shift=3)  # zero padded to 128 x 128 (centred), cropped
    out = model(a, b).frame
    assert out.shape == (1, 3, 71, 101)
    assert torch.isfinite(out).all()
    assert out.min() >= 0
    assert out.max() <= 1
    with torch.inference_mode():
        exported = model.module()(a, b)
    torch.testing.assert_close(exported, out, rtol=0, atol=1e-5)

    frames = model.interpolate_many(a, b, timesteps=[0.25, 0.5, 0.75])
    assert torch.equal(frames[1].frame, out)
    assert torch.equal(frames[2].frame, model(a, b, timestep=0.75).frame)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.model
def test_shared_pyramids_match_whole_frame_at_band_edges() -> None:
    """The two finest levels have partial 96-row bands and the original images need centered padding."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    model = interpolation.load("film", device="cuda", mode="kernels")
    torch.manual_seed(7)
    a, b = (torch.rand(3, 1019, 1023, device="cuda") for _ in range(2))
    times = (0.37, 0.75)
    for result, t in zip(model.interpolate_many(a, b, timesteps=times), times, strict=True):
        assert torch.equal(result.frame, model(a, b, timestep=t).frame)


@pytest.mark.gpu
def test_motion_packing_keeps_offsets_and_last_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare direct and packed writes with a nonzero row offset, two pairs and a short last band."""
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires CUDA")
    gen = torch.Generator(device="cuda").manual_seed(7)

    def inputs(channels: int) -> torch.Tensor:
        return torch.randn(4, 17, 29, channels, device="cuda", dtype=torch.float16, generator=gen).permute(0, 3, 1, 2)

    pair = inputs(3), inputs(64)
    left, right = torch.randn(2, 2, 2, 17, 29, device="cuda", generator=gen)
    direct = film._level_input(pair, (left, right), 128, 6, 3, 16)
    monkeypatch.setattr(film, "_PACK_PIXELS", 2 * 29 * 5)
    packed = film._level_input(pair, (left, right), 128, 6, 3, 16)
    assert torch.equal(direct, packed)
    assert torch.equal(packed[:, 134:136], left[:, :, 3:16].half())
    assert torch.equal(packed[:, 136:138], right[:, :, 3:16].half())
    assert not packed[:, 138:].count_nonzero()


def test_models_trained_for_the_middle_reach_other_times_by_middle_frames() -> None:
    """A stub that blends linearly and records its times: 1/8 steps are exact middles, 1/3 ends with a direct call."""
    model = object.__new__(interpolation.InterpolationModel)
    asked: list[float] = []

    def blend(a: torch.Tensor, b: torch.Tensor, *, timestep: float) -> dict[str, torch.Tensor]:
        asked.append(timestep)
        return {"frame": a.lerp(b, timestep)}

    model._pass = blend
    model._runner = SimpleNamespace(ctx=SimpleNamespace(params=SimpleNamespace(middle_only=True)))
    a, b = torch.zeros(1, 3, 4, 4), torch.ones(1, 3, 4, 4)
    out = model._run(a, b, timestep=(0.25, 0.5, 0.75))
    assert [float(f.mean()) for f in out.values()] == [0.25, 0.5, 0.75]
    assert asked == [0.5] * 3  # the middle frame is made once
    asked.clear()
    third = float(model._run(a, b, timestep=1 / 3)["frame"].mean())
    assert abs(third - 1 / 3) < 1e-6
    assert asked[:-1] == [0.5] * _HALVINGS
    asked.clear()
    assert float(model._run(a, b, timestep=0.0)["frame"].mean()) == 0
    assert asked == [0.0]


def test_video_gives_the_frames_of_each_pair_in_order() -> None:
    """A stub that blends linearly on a clip whose frames are 0, 1 and 2 / 255: one or several times per pair."""
    model = object.__new__(interpolation.InterpolationModel)
    model.device = torch.device("cpu")
    model.variant = SimpleNamespace(ref="stub@1")
    model.backend, model.options = None, {}
    model._check_size = lambda _: None
    model._batched = lambda run, *pair: run(*pair)
    model._run = lambda a, b, *, timestep: (
        {str(i): a.lerp(b, t) for i, t in enumerate(timestep)}
        if isinstance(timestep, tuple)
        else {"frame": a.lerp(b, timestep)}
    )
    clip = [np.full((4, 6, 3), i, np.uint8) for i in range(3)]
    for times in ((0.5,), (0.25, 0.75)):
        out = list(model.video(clip, timesteps=times))
        assert [tuple(r.frame.shape) for r in out] == [(3, 4, 6)] * (2 * len(times))
        want = [i + t for i in range(2) for t in times]
        np.testing.assert_allclose([float(r.frame.mean()) * 255 for r in out], want, rtol=1e-5)
    with pytest.raises(InputError, match="at least 2 frames"):
        model.video(clip[:1])
    with pytest.raises(InputError, match="timesteps"):
        model.video(clip, timesteps=())
    with pytest.raises(InputError, match="frame 1 is"):
        next(model.video([clip[0], clip[1][:2]]))
