"""`matching.stitch` on rendered views of a textured sphere around the camera, with exact matches plus outliers."""

from __future__ import annotations

import importlib
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks._core.errors import InputError
from fastforks.matching import Panorama, SparseMatchingResult, stitch

if TYPE_CHECKING:
    from pathlib import Path

W, H = 160, 120


def _texture(d: np.ndarray) -> np.ndarray:
    """A smooth colour pattern of the unit world directions `[..., 3]` -> `[..., 3]` in [0.2, 0.7]."""
    a = np.sin(5 * d[..., 0] + 2 * d[..., 1]) * np.cos(4 * d[..., 2] - 3 * d[..., 1])
    b = np.sin(6 * d[..., 1] + 3 * d[..., 2] + 1)
    c = np.cos(5 * d[..., 2] - 4 * d[..., 0])
    return 0.45 + 0.25 * np.stack((a, 0.6 * a + 0.4 * b, 0.5 * b + 0.5 * c), -1)


def _rotation(yaw: float, pitch: float = 10.0) -> np.ndarray:
    """World -> camera of a camera turned by `yaw` about the vertical and tilted by `pitch` (degrees)."""
    y, p = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return (ry @ rx).T


class _View:
    def __init__(self, yaw: float, f: float = 200.0, size: tuple[int, int] = (H, W), gain: float = 1.0) -> None:
        self.rot, self.f, self.size = _rotation(yaw), f, size
        h, w = size
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        d = self.rays(np.stack((xs, ys), -1))
        self.image = torch.from_numpy(np.clip(_texture(d) * gain, 0, 1)).permute(2, 0, 1).float()

    def rays(self, px: np.ndarray) -> np.ndarray:
        h, w = self.size
        c = np.concatenate(((px - [(w - 1) / 2, (h - 1) / 2]) / self.f, np.ones_like(px[..., :1])), -1)
        d = c @ self.rot  # R^T c
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def project(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.size
        c = d @ self.rot.T
        front = c[:, 2] > 0.1
        px = self.f * c[:, :2] / np.where(front, c[:, 2], 1)[:, None] + [(w - 1) / 2, (h - 1) / 2]
        return px, front & (px >= 0).all(1) & (px <= [w - 1, h - 1]).all(1)


class _Matcher:
    """Exact matches on a grid of image `i` plus 20 % outliers; `junk` views get random matches only."""

    device = torch.device("cpu")

    def __init__(self, views: list[_View], junk: tuple[int, ...] = ()) -> None:
        self.views, self.junk, self.rng = views, junk, np.random.default_rng(1)

    def match_pairs(self, images: list, pairs: list[tuple[int, int]], **_: object):
        assert len(images) == len(self.views)
        for i, j in pairs:
            a, b = self.views[i], self.views[j]
            if i in self.junk or j in self.junk:
                p1 = self.rng.uniform(0, [W - 1, H - 1], (200, 2))
                p2 = self.rng.uniform(0, [W - 1, H - 1], (200, 2))
            else:
                h, w = a.size
                ys, xs = np.mgrid[4:h:9, 4:w:9].astype(np.float64)
                p1 = np.stack((xs, ys), -1).reshape(-1, 2)
                p2, ok = b.project(a.rays(p1))
                p1, p2 = p1[ok], p2[ok]
                bad = self.rng.random(len(p1)) < 0.2
                p2[bad] = self.rng.uniform(0, [b.size[1] - 1, b.size[0] - 1], (int(bad.sum()), 2))
            k = len(p1)
            yield SparseMatchingResult(
                torch.from_numpy(p1).float(),
                torch.from_numpy(p2).float(),
                torch.arange(k)[:, None].expand(k, 2).clone(),
                torch.ones(k),
                "fake",
                "portable",
            )


def _views() -> list[_View]:
    return [_View(-40), _View(0), _View(40, f=140, size=(84, 112))]


def _angle(r: np.ndarray) -> float:
    return math.degrees(math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1)))


def _rays(pano: Panorama) -> np.ndarray:
    """World directions of the panorama pixels, from the documented pixel -> (u, v) mapping."""
    h, w = pano.mask.shape
    u = (pano.origin[0] + np.arange(w)[None, :]) / pano.scale
    v = (pano.origin[1] + np.arange(h)[:, None]) / pano.scale
    u, v = np.broadcast_arrays(u, v)
    if pano.projection == "planar":
        d = np.stack((u, v, np.ones_like(u)), -1)
    elif pano.projection == "cylindrical":
        d = np.stack((np.sin(u), v, np.cos(u)), -1)
    else:
        d = np.stack((np.sin(u) * np.cos(v), np.sin(v), np.cos(u) * np.cos(v)), -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _frame(pano: Panorama, views: list[_View]) -> np.ndarray:
    """`Q` with `d_gt = Q d_pano`, from the first used photo."""
    k = int(np.flatnonzero(pano.used.numpy())[0])
    return views[k].rot.T @ pano.rotations[k].numpy()


def test_cameras_and_horizon() -> None:
    views = _views()
    pano = stitch([v.image for v in views], matcher=_Matcher(views), max_size=None)  # ty: ignore[invalid-argument-type]
    assert pano.used.all()
    rots = pano.rotations.numpy()
    for i in range(3):
        for j in range(i + 1, 3):
            want = views[j].rot @ views[i].rot.T
            assert _angle((rots[j] @ rots[i].T) @ want.T) < 0.1
    np.testing.assert_allclose(pano.focals.numpy(), [v.f for v in views], rtol=0.01)
    q = _frame(pano, views)
    assert q[1, 1] > 0.9999  # the panorama's y axis is the true vertical (the common 10 degree tilt removed)
    assert pano.projection == "cylindrical"  # 124 degrees wide, within 50 degrees of the horizon


@pytest.mark.parametrize(
    ("projection", "blend"),
    [("spherical", "multiband"), ("cylindrical", "feather"), ("planar", "multiband"), ("planar", "feather")],
)
def test_panorama_matches_the_scene(projection: str, blend: str) -> None:
    views = _views()
    pano = stitch(
        [v.image for v in views],
        matcher=_Matcher(views),  # ty: ignore[invalid-argument-type]
        projection=projection,  # ty: ignore[invalid-argument-type]
        blend=blend,  # ty: ignore[invalid-argument-type]
        max_size=None,
    )
    assert pano.projection == projection
    mask = pano.mask.numpy()
    want = _texture(_rays(pano) @ _frame(pano, views).T)
    got = pano.image.permute(1, 2, 0).numpy()
    err = np.abs(got - want)[mask]
    assert np.median(err) < 0.01
    assert np.quantile(err, 0.95) < 0.03
    assert (got[~mask] == 0).all()
    covered = np.zeros_like(mask)  # pixels any photo sees
    d = _rays(pano).reshape(-1, 3) @ _frame(pano, views).T
    for v in views:
        covered |= v.project(d)[1].reshape(mask.shape)
    assert (mask == covered).mean() > 0.99


def test_exposure_gains() -> None:
    views = [_View(-40), _View(0, gain=0.8), _View(40)]
    pano = stitch([v.image for v in views], matcher=_Matcher(views), blend="feather", max_size=None)  # ty: ignore[invalid-argument-type]
    g = pano.gains.numpy()
    assert 1.1 < g[1] / g[0] < 1 / 0.8  # towards 1 / 0.8; the prior (gains near 1) pulls it back, as in OpenCV
    assert g[2] / g[0] == pytest.approx(1, rel=0.05)


def test_full_circle() -> None:
    views = [_View(yaw, f=120) for yaw in range(0, 360, 45)]
    pano = stitch([v.image for v in views], matcher=_Matcher(views), max_size=None)  # ty: ignore[invalid-argument-type]
    assert pano.used.all()
    w = pano.mask.shape[1]
    assert w == pytest.approx(2 * math.pi * pano.scale)
    assert pano.origin[0] == -w / 2
    assert pano.mask.any(0).all()  # every longitude
    rots = pano.rotations.numpy()
    for i in range(8):
        j = (i + 1) % 8
        assert _angle((rots[j] @ rots[i].T) @ (views[j].rot @ views[i].rot.T).T) < 0.1


def test_unrelated_photo_is_left_out_and_fixed_focal() -> None:
    views = [_View(-40), _View(0), _View(40), _View(0)]
    with pytest.warns(UserWarning, match="photos 3 share too little"):
        pano = stitch(
            [v.image for v in views],
            matcher=_Matcher(views, junk=(3,)),  # ty: ignore[invalid-argument-type]
            focal=210,
            max_size=None,
        )
    assert pano.used.tolist() == [True, True, True, False]
    assert torch.isnan(pano.rotations[3]).all()
    assert torch.isnan(pano.focals[3])
    np.testing.assert_allclose(pano.focals[:3].numpy(), 210)


def test_max_size_scales_back_to_photo_pixels() -> None:
    views = _views()
    pano = stitch([v.image for v in views], matcher=_Scaled(views, 0.5), max_size=80)  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(pano.focals.numpy(), [v.f for v in views], rtol=0.02)


class _Scaled(_Matcher):
    """Matches in images scaled by `s` (what `stitch` passes after `max_size`)."""

    def __init__(self, views: list[_View], s: float) -> None:
        super().__init__(views)
        self.s = s

    def match_pairs(self, images: list, pairs: list[tuple[int, int]], **kw: object):
        for (i, j), r in zip(pairs, super().match_pairs(images, pairs, **kw), strict=True):
            s1, s2 = (images[k].shape[-1] / self.views[k].size[1] for k in (i, j))
            yield SparseMatchingResult(
                (r.keypoints1 + 0.5) * s1 - 0.5, (r.keypoints2 + 0.5) * s2 - 0.5, r.pairs, r.scores, "fake", "portable"
            )


def test_errors() -> None:
    views = _views()
    images = [v.image for v in views]
    m = _Matcher(views)
    with pytest.raises(InputError, match="at least 2"):
        stitch(images[:1], matcher=_Matcher(views[:1]))  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="projection"):
        stitch(images, matcher=m, projection="fisheye")  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="blend"):
        stitch(images, matcher=m, blend="max")  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="focal"):
        stitch(images, matcher=m, focal=-1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="pairs"):
        stitch(images, matcher=m, pairs=[(0, 0)])  # ty: ignore[invalid-argument-type]
    apart = [_View(0), _View(120)]
    with pytest.raises(InputError, match="no two of the 2 photos"):
        stitch([v.image for v in apart], matcher=_Matcher(apart))  # ty: ignore[invalid-argument-type]
    wide = [_View(yaw) for yaw in range(-100, 101, 40)]
    with pytest.raises(InputError, match="planar"):
        stitch([v.image for v in wide], matcher=_Matcher(wide), projection="planar", max_size=None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="list of photos or a folder"):
        stitch("missing.jpg", matcher=m)  # ty: ignore[invalid-argument-type]


def test_folder_input(tmp_path: Path) -> None:
    views = _views()
    for k, v in enumerate(views):
        Image.fromarray((v.image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(tmp_path / f"{k}.png")
    (tmp_path / "notes.txt").write_text("not a photo")
    pano = stitch(tmp_path, matcher=_Matcher(views))  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(pano.focals.numpy(), [v.f for v in views], rtol=0.01)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InputError, match="no images"):
        stitch(empty, matcher=_Matcher(views))  # ty: ignore[invalid-argument-type]


def _multiband_reference(cams, gains, canvas, bands):
    """The pre-0.3.1 blend: every photo's pyramid on the whole canvas (the exactness reference of the windowed one)."""
    S = importlib.import_module("fastforks.matching.stitch")  # noqa: N806

    h, w = canvas.size
    step = 2**bands
    size = (-(-h // step) * step, -(-w // step) * step)
    best = torch.zeros(size)
    owner = torch.full(size, -1, dtype=torch.long)
    regions = []
    for k, cam in enumerate(cams):
        rows, cols = S._region(cam, canvas, 8 * step)
        regions.append((rows, cols))
        weight = S._sample(cam, canvas, rows, cols)[1]
        sub = best[rows[:, None], cols]
        win = weight > sub
        best[rows[:, None], cols] = torch.where(win, weight, sub)
        owner[rows[:, None], cols] = torch.where(win, k, owner[rows[:, None], cols])
    num = [torch.zeros(1, 3, size[0] >> s, size[1] >> s) for s in range(bands + 1)]
    den = [torch.zeros(1, 1, size[0] >> s, size[1] >> s) for s in range(bands + 1)]
    for k, (cam, g) in enumerate(zip(cams, gains, strict=True)):
        rows, cols = regions[k]
        image = torch.zeros(1, 3, *size)
        image[0, :, rows[:, None], cols] = S._sample(cam, canvas, rows, cols)[0] * float(g)
        lap = S._laplacian(image, bands, canvas.wrap)
        seam = S._gaussian((owner == k).float()[None, None], bands, canvas.wrap)
        for s in range(bands + 1):
            num[s] += lap[s] * seam[s]
            den[s] += seam[s]
    out = num[bands] / den[bands].clamp_min(1e-8)
    for s in range(bands - 1, -1, -1):
        out = S._up(out, canvas.wrap) + num[s] / den[s].clamp_min(1e-8)
    mask = best[:h, :w] > 0
    return out[0, :, :h, :w].clamp(0, 1) * mask, mask


@pytest.mark.parametrize("wrap", [False, True])
def test_multiband_window_equals_whole_canvas_blend(wrap: bool) -> None:  # noqa: FBT001
    """The per-photo window pyramid gives the whole-canvas blend (a strip and a full circle)."""
    S = importlib.import_module("fastforks.matching.stitch")  # noqa: N806

    gen = torch.Generator().manual_seed(0)
    n, f, h, w = (8, 40.0, 32, 48) if wrap else (10, 60.0, 40, 56)
    step = 2 * math.pi / n if wrap else 0.3
    cams = []
    for k in range(n):
        base = torch.rand(3, 4, 6, generator=gen)
        img = torch.nn.functional.interpolate(base[None], size=(h, w), mode="bilinear")[0]
        rot = torch.from_numpy(_rotation(math.degrees(k * step - (0 if wrap else 1.35)), 0.0)).float()
        cams.append((img, f, rot))
    bands = 2
    canvas = S._canvas(cams, "cylindrical", bands)
    assert canvas.wrap == wrap
    gains = np.linspace(0.9, 1.1, n)
    new = S._multiband(cams, gains, canvas, bands)
    ref = _multiband_reference(cams, gains, canvas, bands)
    assert torch.equal(new[1], ref[1])
    torch.testing.assert_close(new[0], ref[0], atol=1e-5, rtol=0)
