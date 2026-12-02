"""`depth.refocus`, `depth.relight` and `depth.parallax` against analytic ground truth (no models: depth results built
by hand): a point light blurs into a disc of the expected radius, a sphere relights as Lambert, a fronto-parallel plane
moves by a pure translation, and hole filling never changes a rendered pixel."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

from fastforks import depth
from fastforks._core.errors import InputError
from fastforks.depth import DepthResult


def _result(**maps: torch.Tensor) -> DepthResult:
    fields = dict.fromkeys(("depth", "inverse_depth", "points", "intrinsics", "confidence", "mask", "normals"))
    fields.update(maps)
    return DepthResult(**fields, extras={}, kind="metric", model="stub@1", backend="portable")


def _srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0.0031308) ** (1 / 2.4) - 0.055)


def _linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# --- refocus ---


def test_refocus_blurs_a_point_light_into_a_disc_of_the_expected_radius() -> None:
    h, w, radius = 64, 128, 6.0
    z = torch.ones(h, w)
    z[:, w // 2 :] = 10.0  # left half near (in focus), right half far
    image = torch.zeros(3, h, w)
    image[:, 32, 96] = 1.0
    aperture = radius / math.hypot(h, w)  # nearness 0 vs focus 1: radius px
    out = depth.refocus(image, focus=1.0, aperture=aperture, depth=_result(depth=z))
    assert out.focus.item() == pytest.approx(1.0)
    assert out.radius[0, 96].item() == pytest.approx(-radius)
    yy, xx = np.mgrid[:h, :w]
    dist = np.hypot(yy - 32, xx - 96)
    disc = np.clip(radius + 0.5 - dist, 0, 1)
    expected = disc / disc.sum()  # the light's energy spread over the disc, in linear light
    got = _linear(out.image[0].numpy().astype(np.float64))
    region = xx >= w // 2 + radius + 2
    np.testing.assert_allclose(got[region], expected[region], atol=2e-5)
    assert (got[dist > radius + 1] < 1e-5).all()
    assert (got[dist < radius - 0.5] > 0.9 / disc.sum()).all()


def test_refocus_keeps_the_subject_and_an_in_focus_photo_unchanged() -> None:
    h, w = 48, 64
    image = torch.rand(3, h, w, generator=torch.Generator().manual_seed(0))
    z = torch.linspace(5, 10, w).expand(h, w).clone()
    alpha = torch.zeros(h, w)
    alpha[10:30, 20:40] = 1.0
    z[alpha > 0] = 1.0  # the subject is the nearest object
    out = depth.refocus(image, aperture=0.05, subject=alpha, depth=_result(depth=z))
    assert out.focus.item() == pytest.approx(1.0)
    inside = alpha > 0
    torch.testing.assert_close(out.image[:, inside], image[:, inside], atol=1e-5, rtol=0)
    assert (out.image[:, ~inside] - image[:, ~inside]).abs().mean() > 0.02
    still = depth.refocus(image, aperture=0.0, depth=_result(depth=z))
    torch.testing.assert_close(still.image, image, atol=1e-5, rtol=0)


def test_refocus_keeps_the_focus_plane_sharp_with_many_layers() -> None:
    h, w = 128, 192  # aperture 0.2: radii -23..23 px, more than the layer limit, so layers are 2 px apart
    image = torch.rand(3, h, w, generator=torch.Generator().manual_seed(0))
    inv = torch.linspace(0, 1, w).expand(h, w).clone()
    inv[:, 76:116] = 0.5  # a band at the focus plane
    out = depth.refocus(image, focus=0.5, aperture=0.2, depth=_result(inverse_depth=inv))
    assert out.radius.min() < -20
    assert out.radius.max() > 20
    band = (slice(None), slice(30, h - 30), slice(90, 102))  # farther than any blur reaches from outside the band
    torch.testing.assert_close(out.image[band], image[band], atol=1e-5, rtol=0)


@pytest.mark.parametrize("kind", ["affine_invariant", "affine_invariant_log"])
def test_refocus_spreads_shifted_relative_depth_by_its_order(kind: str) -> None:
    d = torch.linspace(-1 if kind.endswith("log") else 0, 1, 101).expand(4, 101).clone()  # Marigold: near to far
    res = dataclasses.replace(_result(depth=d), kind=kind)
    near = depth.refocus(torch.rand(3, 4, 101), aperture=0.0, depth=res).nearness[0]
    assert (near.diff() <= 0).all()
    assert near[50].item() == pytest.approx(0.5, abs=0.02)  # not 1 / depth: that crowds most pixels near 0 (or 1)


def test_refocus_takes_batches_and_checks_its_inputs() -> None:
    image = torch.rand(2, 3, 16, 24)
    z = torch.linspace(1, 4, 24).expand(2, 16, 24).clone()
    out = depth.refocus(image, focus=(3, 8), aperture=0.02, depth=_result(depth=z))
    assert out.image.shape == (2, 3, 16, 24)
    assert out.focus.shape == (2,)
    assert "Refocused(" in repr(out)
    with pytest.raises(InputError, match="aperture"):
        depth.refocus(image, aperture=-1, depth=_result(depth=z))
    with pytest.raises(InputError, match="outside the image"):
        depth.refocus(image, focus=(30, 8), depth=_result(depth=z))
    with pytest.raises(InputError, match="nearness"):
        depth.refocus(image, focus=1.5, depth=_result(depth=z))
    with pytest.raises(InputError, match="depth result has maps"):
        depth.refocus(image, depth=_result(depth=torch.ones(8, 8)))


# --- relight ---


def _sphere(n: int = 65, r: float = 30.0) -> tuple[torch.Tensor, torch.Tensor]:
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    x, y = (xx - c) / r, (yy - c) / r
    inside = x**2 + y**2 < 1
    nz = -np.sqrt(np.clip(1 - x**2 - y**2, 0, 1))  # facing the camera (z forward)
    normals = np.stack((x, y, nz), -1) * inside[..., None]
    return torch.from_numpy(normals).float(), torch.from_numpy(inside)


def test_relight_of_a_sphere_is_lambert() -> None:
    normals, inside = _sphere()
    light = np.array([1.0, -1.0, -1.0])
    image = torch.full((3, 65, 65), 0.8)
    out = depth.relight(image, light, strength=1.0, ambient=0.0, normals=_result(normals=normals, mask=inside))
    lam = np.clip(normals.numpy().astype(np.float64) @ (light / np.linalg.norm(light)), 0, None)
    expected = _srgb(_linear(0.8) * lam)
    m = inside.numpy()
    np.testing.assert_allclose(out.image[0].numpy()[m], expected[m], atol=1e-4)
    np.testing.assert_allclose(out.shading.numpy()[m], lam[m], atol=1e-5)
    assert torch.equal(out.image[:, ~inside], image[:, ~inside])  # no normal: unchanged
    flipped = depth.relight(image, light, strength=1.0, ambient=0.0, normals=_result(normals=-normals, mask=inside))
    torch.testing.assert_close(flipped.image, out.image)  # normals are turned towards the camera


def test_relight_normals_from_points_and_soft_shading() -> None:
    h, w, f = 32, 40, 30.0
    k = torch.tensor([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    plane = _result(depth=torch.full((h, w), 2.0), intrinsics=k)
    image = torch.full((1, 3, h, w), 0.5)
    out = depth.relight(image, (0, 0, -1), strength=1.0, ambient=0.0, normals=plane)
    np.testing.assert_allclose(
        out.normals[0, 5:-5, 5:-5].numpy(), np.broadcast_to([0, 0, -1], (h - 10, w - 10, 3)), atol=1e-5
    )
    np.testing.assert_allclose(out.image.numpy(), 0.5, atol=1e-4)  # facing the light: Lambert 1
    grazing = depth.relight(image, (1, 0, 0), strength=1.0, ambient=0.0, soft=1.0, normals=plane)
    np.testing.assert_allclose(grazing.shading[0, 5:-5, 5:-5].numpy(), 0.5, atol=1e-5)  # (0 + 1) / (1 + 1)
    with pytest.raises(InputError, match="light"):
        depth.relight(image, (0, 0, 0), normals=plane)
    with pytest.raises(InputError, match="needs normals"):
        depth.relight(image, normals=_result(inverse_depth=torch.ones(h, w)))


# --- parallax ---


class _Fill:
    """A stub inpainting model: fills with grey and records the masks."""

    def __init__(self) -> None:
        self.masks: list[torch.Tensor] = []

    def __call__(self, image: torch.Tensor, *, mask: torch.Tensor) -> object:
        self.masks.append(mask)
        return type("R", (), {"image": torch.full_like(image, 0.5)})()


def _plane(h: int = 48, w: int = 64, f: float = 40.0, z: float = 2.0) -> tuple[torch.Tensor, DepthResult]:
    image = torch.rand(3, h, w, generator=torch.Generator().manual_seed(1))
    k = torch.tensor([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    return image, _result(depth=torch.full((h, w), z), intrinsics=k)


def test_parallax_of_a_fronto_parallel_plane_is_a_translation() -> None:
    image, plane = _plane()
    pose = torch.eye(4)
    pose[0, 3] = 3 * 2.0 / 40  # 3 px to the right
    pose[1, 3] = -2 * 2.0 / 40  # 2 px up
    clip = depth.parallax(image, pose[None], depth=plane)
    ref = (image * 255).round().byte()
    got = clip.frames[0]
    assert (got[:, :-2, 3:].int() - ref[:, 2:, :-3].int()).abs().max() <= 1
    expected_holes = torch.zeros(48, 64, dtype=torch.bool)
    expected_holes[:, :3] = True
    expected_holes[-2:, :] = True
    assert torch.equal(clip.holes[0], expected_holes)


def test_parallax_keeps_masked_pixels_such_as_the_sky_as_a_far_plane() -> None:
    image, plane = _plane()
    mask = torch.ones(48, 64, dtype=torch.bool)
    mask[:12] = False  # the sky: no point
    plane = dataclasses.replace(plane, mask=mask)
    clip = depth.parallax(image, "orbit", frames=4, amount=0.05, depth=plane)
    assert torch.equal(clip.frames[0], (image * 255).round().byte())  # the first frame is the photo, sky included
    assert not clip.holes[0].any()
    assert clip.holes[:, :12].float().mean() < 0.1  # the sky moves, it is not a hole to fill


def test_hole_filling_never_changes_rendered_pixels() -> None:
    image, plane = _plane()
    pose = torch.eye(4)
    pose[0, 3] = 0.137  # a sub-pixel shift: bilinear splats
    stretch = depth.parallax(image, pose[None], depth=plane)
    stub = _Fill()
    lama = depth.parallax(image, pose[None], depth=plane, fill="inpaint", inpaint=stub)  # type: ignore[arg-type]
    holes = stretch.holes[0]
    assert holes.any()
    assert torch.equal(lama.holes, stretch.holes)
    assert torch.equal(stretch.frames[0][:, ~holes], lama.frames[0][:, ~holes])
    assert (lama.frames[0][:, holes] == 128).all()
    assert torch.equal(stub.masks[0][0, 0].bool(), holes)
    assert (stretch.frames[0][:, holes] > 0).any()  # stretched from the neighbours


def test_wide_holes_are_stretched_from_the_rendered_pixels() -> None:
    image, plane = _plane()
    image[:, :, 30:] = torch.tensor([0.2, 0.4, 0.6])[:, None, None]  # one colour next to the uncovered border
    pose = torch.eye(4)
    pose[0, 3] = -25 * 2.0 / 40  # 25 px to the left: a 25 px border on the right, wider than the stretch rings
    clip = depth.parallax(image, pose[None], depth=plane)
    holes = clip.holes[0]
    assert holes[:, -25:].all()
    assert not holes[:, :-25].any()
    ref = (image * 255).round().byte()
    assert torch.equal(clip.frames[0][:, :, :-25], ref[:, :, 25:])
    assert (clip.frames[0][:, holes] == torch.tensor([51, 102, 153], dtype=torch.uint8)[:, None]).all()


def test_parallax_paths_loop_and_the_dolly_zoom_keeps_the_pivot_size() -> None:
    image, plane = _plane()
    for name in ("orbit", "dolly", "dolly_zoom"):
        clip = depth.parallax(image, name, frames=8, amount=0.2, depth=plane)
        assert clip.frames.shape == (8, 3, 48, 64)
        torch.testing.assert_close(clip.poses[0], torch.eye(4))
        assert (clip.poses[4] - torch.eye(4)).abs().max() > 0.01
    pivot = torch.tensor([0.5, -0.3, 2.0, 1.0])  # on the median depth plane
    clip = depth.parallax(image, "dolly_zoom", frames=8, amount=0.3, depth=plane)
    q = (clip.poses @ pivot)[:, :3]
    uv = (clip.intrinsics @ q[..., None])[..., 0]
    uv = uv[:, :2] / uv[:, 2:]
    torch.testing.assert_close(uv, uv[:1].expand_as(uv), atol=1e-4, rtol=0)
    with pytest.raises(InputError, match="3D points"):
        depth.parallax(image, depth=_result(inverse_depth=torch.ones(48, 64)))
    with pytest.raises(InputError, match="one image"):
        depth.parallax(image[None], depth=plane)
    with pytest.raises(InputError, match="path"):
        depth.parallax(image, "spin", depth=plane)  # type: ignore[arg-type]


def test_points_without_intrinsics_fit_a_pinhole_and_shifted_points_are_refused() -> None:
    """Models with points but no intrinsics (UniK3D): the pinhole is fitted; affine-invariant points (PointDiT) still
    relight (normals do not change under a scale and shift), parallax refuses them (the camera centre is unknown)."""
    image, plane = _plane()
    k = plane.intrinsics
    assert k is not None
    v, u = torch.meshgrid(torch.arange(48.0), torch.arange(64.0), indexing="ij")
    z = torch.full((48, 64), 2.0)
    pts = torch.stack(((u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z), -1)
    pose = torch.eye(4)
    pose[0, 3] = 3 * 2.0 / 40
    want = depth.parallax(image, pose[None], depth=plane)
    got = depth.parallax(image, pose[None], depth=_result(points=pts))
    torch.testing.assert_close(got.intrinsics, want.intrinsics, atol=1e-3, rtol=0)
    assert torch.equal(got.holes, want.holes)
    assert (got.frames.int() - want.frames.int()).abs().max() <= 1
    shifted = dataclasses.replace(_result(points=pts + 5), kind="affine_invariant")
    lit = depth.relight(image, (0, 0, -1), strength=1.0, ambient=0.0, normals=shifted)
    np.testing.assert_allclose(lit.normals[5:-5, 5:-5].numpy(), np.broadcast_to([0, 0, -1], (38, 54, 3)), atol=1e-5)
    with pytest.raises(InputError, match="unknown 3-D shift"):
        depth.parallax(image, pose[None], depth=shifted)
