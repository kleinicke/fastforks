"""Heatmap pose decoding of every heatmap family (CPU, no weights): the sub-pixel refinement stays near the argmax.

The reference DARK step (mmpose `refine_keypoints_dark[_udp]`, HF ViTPose) divides by the log heatmap's curvature
unbounded: a low-confidence peak where the blurred map is flat or saddle-shaped there (here: the argmax at the edge of
the clipped floor, scaled through the singular point) lands hundreds to thousands of pixels away (Sapiens2 pose:
upstream bf16 vs fp32 8852 px). `fastforks.shared.topdown.dark_step` bounds it to the blur radius; shorter steps
are bit-identical.
"""

from __future__ import annotations

import importlib
import math
import pkgutil

import pytest
import torch

import fastforks.pose.models
from fastforks.pose.models.hrnet import model as hrnet
from fastforks.pose.models.hrnet.params import STRIDE
from fastforks.pose.models.sapiens2_pose import model as sapiens2_pose
from fastforks.pose.models.vitpose import model as vitpose
from fastforks.pose.models.vitpose.params import CLIP, RADIUS, SIGMA
from fastforks.shared import topdown
from fastforks.shared.topdown.host import dark

# family: (decode, output units per heatmap pixel, refines with the DARK step)
FAMILIES = {"hrnet": (hrnet.decode, STRIDE, False), "sapiens2_pose": (sapiens2_pose.decode, 1, True),
            "vitpose": (vitpose.decode, 1, True)}  # fmt: skip


def _steps(name: str, hm: torch.Tensor) -> torch.Tensor:
    """Per-axis distance `[P, K, 2]` of the decoded keypoints from the argmax, heatmap pixels."""
    decode, unit, _ = FAMILIES[name]
    coords, _ = decode(hm)
    idx = hm.flatten(2).argmax(-1)
    w = hm.shape[-1]
    return coords / unit - torch.stack([idx % w, idx // w], -1).float()


def _degenerate(n: int = 1500) -> torch.Tensor:
    """`[n, 1, 32, 24]` low-confidence maps: a peak with more mass to its right, scaled across the clip floor (1e-3).

    The argmax sits where the clipped log map turns from concave to convex: its curvature crosses 0 along the scale.
    """
    hm = torch.zeros(32, 24)
    hm[16, 10] = 1.0  # the argmax
    hm[15:18, 11:15] = 0.99  # more mass to the right: the blurred map still rises at the argmax
    return hm * torch.logspace(-4, -1, n)[:, None, None, None]


def test_every_heatmap_family_is_checked() -> None:
    found = set()
    for m in pkgutil.iter_modules(fastforks.pose.models.__path__):
        mod = importlib.import_module(f"fastforks.pose.models.{m.name}.model")
        if "of float32 heatmaps" in ((getattr(mod, "decode", None) and mod.decode.__doc__) or ""):
            found.add(m.name)
    assert found == set(FAMILIES)


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_degenerate_peaks_stay_near_the_argmax(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    hm = _degenerate()
    steps = _steps(name, hm)
    assert steps.isfinite().all()
    assert steps.abs().max() <= topdown.DARK_BOUND
    if FAMILIES[name][2]:  # the reference's unbounded step on the same maps: the outlier
        monkeypatch.setattr(topdown, "DARK_BOUND", math.inf)
        assert _steps(name, hm).abs().max() > 50


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_well_posed_peaks_are_unchanged(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(48.0), indexing="ij")
    c = torch.rand(32, 1, 2, generator=g) * torch.tensor([30.0, 40.0]) + torch.tensor([9.0, 12.0])
    s = 1.5 + 3 * torch.rand(32, 1, 1, 1, generator=g)
    hm = torch.exp(-((x - c[..., 0, None, None]) ** 2 + (y - c[..., 1, None, None]) ** 2) / (2 * s**2)) * 0.9
    hm = hm + 0.02 * torch.rand(hm.shape, generator=g)  # noise: not exactly symmetric
    coords, _ = FAMILIES[name][0](hm)
    monkeypatch.setattr(topdown, "DARK_BOUND", math.inf)
    unbounded, _ = FAMILIES[name][0](hm)
    assert torch.equal(coords, unbounded)
    if FAMILIES[name][2]:
        torch.testing.assert_close(coords, c, atol=0.15, rtol=0)


def test_dark_step_bounds_singular_and_keeps_nan() -> None:
    z = torch.zeros(4)
    dx = torch.tensor([0.3, 0.3, 0.3, math.nan])
    dxx = torch.tensor([-1.0, 0.0, -topdown.DARK_EPS, -1.0])  # well posed, flat, exactly singular, NaN
    ox, oy = topdown.dark_step(dx, z, dxx, torch.full((4,), -1.0), z)
    assert ox[0].item() == pytest.approx(-0.3)
    assert ox[1].item() == topdown.DARK_BOUND  # the reference: 0.3 / eps = 2.5e6 px
    assert ox[2].item() == 0.0  # the reference: inf
    assert ox[3].isnan()
    assert oy[:3].tolist() == [0.0, 0.0, 0.0]


def test_the_bound_is_the_blur_radius() -> None:
    """The 3 x 3 stencil of the blurred log map sees the heatmap only within the blur radius of the argmax."""
    assert vitpose.RADIUS == sapiens2_pose.BLUR // 2 == topdown.DARK_BOUND


def test_vitpose_decode_matches_the_full_blur() -> None:
    """ViTPose blurs only the nine values DARK reads: as the whole map blurred (host `dark`), borders included."""

    g = torch.Generator().manual_seed(0)
    hm = torch.rand(4, 17, 64, 48, generator=g) * 0.2
    peaks = [(0, 0), (63, 47), (0, 20), (30, 47), (1, 1), (62, 46), (5, 3), (40, 0)]  # corners, edges, near them
    for j, (y, x) in enumerate(peaks):
        hm[:, j, y, x] = 1.0
    coords, score = vitpose.decode(hm)
    ref, ref_score = dark(hm.numpy(), SIGMA, RADIUS, CLIP)
    assert torch.equal(score, torch.from_numpy(ref_score))
    # the two sum the taps in another order: a few ulp in the nine values, up to 1.1e-4 px on a flat noise peak (ARM)
    torch.testing.assert_close(coords, torch.from_numpy(ref), atol=5e-4, rtol=0)
