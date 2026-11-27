"""The classical multi-photo merges on rendered views of a textured plane, with exact matches plus outliers.

`restoration.merge_exposures`, `focus_stack`, `merge_burst`, `clean_plate` and `matching.mosaic`; no model is
loaded (a fake matcher or `align="none", device="cpu"`).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as tf

from fastforks._core.errors import InputError
from fastforks.matching import Mosaic, SparseMatchingResult, mosaic
from fastforks.restoration import _stack as st
from fastforks.restoration import clean_plate, focus_stack, merge_burst, merge_exposures
from fastforks.stereo.geometry.homography import warp_homography

H, W = 96, 128


def _texture(h: int = 240, w: int = 320, seed: int = 0) -> torch.Tensor:
    """`[3, h, w]` in about `[0.1, 0.9]`: coarse colour blobs plus fine detail (for the focus measure)."""
    g = torch.Generator().manual_seed(seed)
    coarse = tf.interpolate(
        torch.rand(1, 3, h // 16, w // 16, generator=g), (h, w), mode="bicubic", align_corners=False
    )
    fine = tf.interpolate(torch.rand(1, 3, h // 2, w // 2, generator=g), (h, w), mode="bilinear", align_corners=False)
    return (0.1 + 0.5 * coarse + 0.3 * fine)[0].clamp(0, 1)


def _shift(x: float, y: float, angle: float = 0.0, zoom: float = 1.0, tilt: float = 0.0) -> np.ndarray:
    """Texture -> photo pixels: a similarity (degrees, zoom about the origin), a shift and a perspective tilt."""
    c, s = math.cos(math.radians(angle)) * zoom, math.sin(math.radians(angle)) * zoom
    return np.array([[c, -s, x], [s, c, y], [tilt, 0.0, 1.0]])


def _render(texture: torch.Tensor, homs: list[np.ndarray], size: tuple[int, int] = (H, W)) -> list[torch.Tensor]:
    return [warp_homography(texture, torch.from_numpy(h), size).clamp(0, 1) for h in homs]


def _apply(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = x @ h[:, :2].T + h[:, 2]
    return y[:, :2] / y[:, 2:]


class _Planar:
    """Exact matches on a grid of photo `i` (through the true texture -> photo homographies) plus 20 % outliers;
    `junk` photos get random matches only."""

    device = torch.device("cpu")
    sparse = True

    def __init__(self, homs: list[np.ndarray], junk: tuple[int, ...] = (), scale: float = 1.0) -> None:
        self.homs, self.junk, self.scale, self.rng = homs, junk, scale, np.random.default_rng(1)
        self.calls = 0

    def match_pairs(self, images: list, pairs: list[tuple[int, int]], **_: object):
        self.calls += len(pairs)
        s = np.diag([self.scale, self.scale, 1.0])  # the photos the matcher sees may be scaled down
        for i, j in pairs:
            h, w = images[i].shape[-2:]
            hj, wj = images[j].shape[-2:]
            if i in self.junk or j in self.junk:
                p1 = self.rng.uniform(0, [w - 1, h - 1], (300, 2))
                p2 = self.rng.uniform(0, [wj - 1, hj - 1], (300, 2))
            else:
                ys, xs = np.mgrid[3:h:6, 3:w:6].astype(np.float64)
                p1 = np.stack((xs, ys), -1).reshape(-1, 2)
                p2 = _apply(s @ self.homs[j] @ np.linalg.inv(self.homs[i]) @ np.linalg.inv(s), p1)
                ok = (p2 >= 0).all(1) & (p2 <= [wj - 1, hj - 1]).all(1)
                p1, p2 = p1[ok], p2[ok]
                bad = self.rng.random(len(p1)) < 0.2
                p2[bad] = self.rng.uniform(0, [wj - 1, hj - 1], (int(bad.sum()), 2))
            k = len(p1)
            yield SparseMatchingResult(
                torch.from_numpy(p1).float(),
                torch.from_numpy(p2).float(),
                torch.arange(k)[:, None].expand(k, 2).clone(),
                torch.ones(k),
                "fake",
                "portable",
            )


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(-10 * torch.log10((a - b).square().mean()))


# --- pyramid -----------------------------------------------------------------------------------------------------


def test_pyramid_resampling_matches_the_burt_adelson_filters() -> None:
    """`downsample` = 5-tap binomial at every second pixel, `upsample` = the zero-inserted expand (x4), edges
    repeated; a full blend of one image with any weights gives the image back."""
    x = torch.rand(2, 3, 20, 26, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    k = torch.tensor(st._KERNEL, dtype=torch.float64)
    blur = tf.pad(x.reshape(6, 1, 20, 26), (2, 2, 2, 2), mode="replicate")
    blur = tf.conv2d(tf.conv2d(blur, k.view(1, 1, 1, 5)), k.view(1, 1, 5, 1)).reshape(2, 3, 20, 26)
    assert torch.allclose(st.downsample(x), blur[..., ::2, ::2], atol=1e-12)
    zero = torch.zeros(6, 1, 40, 52, dtype=torch.float64)
    zero[..., ::2, ::2] = 4 * x.reshape(6, 1, 20, 26)
    up = tf.conv2d(tf.conv2d(tf.pad(zero, (2, 2, 2, 2)), k.view(1, 1, 1, 5)), k.view(1, 1, 5, 1)).reshape(
        x.shape[0], 3, 40, 52
    )
    assert torch.allclose(st.upsample(x)[..., 2:-2, 2:-2], up[..., 2:-2, 2:-2], atol=1e-12)
    one = x[:1].float()
    assert torch.allclose(st.blend(one, torch.rand(1, 20, 26) + 0.1), one[0], atol=1e-5)


# --- exposure brackets -------------------------------------------------------------------------------------------


def _brackets(times: list[float], homs: list[np.ndarray] | None = None) -> tuple[list[torch.Tensor], torch.Tensor]:
    """8-bit sRGB brackets of a radiance of about 7 stops (`[1/16, 6]`, coloured).

    Also returns the linear values of the middle exposure without clipping.
    """
    tex = _texture()
    grey = tex.mean(0)
    grey = (grey - grey.min()) / (grey.max() - grey.min())
    radiance = 2.0 ** (grey * 6.6 - 4) * (0.6 + 0.4 * tex)
    views = [radiance[:, 40 : 40 + H, 60 : 60 + W]] * len(times) if homs is None else _render(radiance, homs)
    out = [torch.round(st.linear_to_srgb((v * t).clamp(0, 1)) * 255) / 255 for v, t in zip(views, times, strict=True)]
    return out, views[len(times) // 2] * times[len(times) // 2]


TIMES = [0.125, 0.5, 2.0]


def test_hdr_radiance_and_measured_exposures() -> None:
    photos, radiance = _brackets(TIMES)
    out = merge_exposures(photos[::-1], method="hdr", align="none", device="cpu")  # any order: sorted by brightness
    assert out.reference == 1
    np.testing.assert_allclose(out.exposures.numpy(), [4.0, 1.0, 0.25], rtol=0.03)
    ratio = torch.log2(out.radiance.clamp_min(1e-6) / radiance)
    assert float(ratio.std()) < 0.05  # one scale everywhere: dark parts from the long, bright from the short exposure
    assert abs(float(ratio.median())) < 0.05
    assert not out.ghosts.any()
    best = max(
        _psnr(torch.log2(radiance.clamp_min(1e-3)), torch.log2(st.srgb_to_linear(p).clamp_min(1e-3) * TIMES[1] / t))
        for p, t in zip(photos, TIMES, strict=True)
    )
    assert _psnr(torch.log2(radiance), torch.log2(out.radiance.clamp_min(1e-3))) > best + 5


def test_hdr_file(tmp_path) -> None:
    photos, _ = _brackets(TIMES)
    out = merge_exposures(photos, method="hdr", align="none", device="cpu", exposures=TIMES)
    path = out.save_hdr(tmp_path / "x.hdr")
    data = path.read_bytes()
    assert data.startswith(b"#?RADIANCE\n")
    assert f"-Y {H} +X {W}\n".encode() in data
    assert len(data) == data.index(b"+X 128\n") + 7 + H * W * 4
    with pytest.raises(InputError, match="no radiance"):
        merge_exposures(photos, align="none", device="cpu").save_hdr(tmp_path / "y.hdr")


def test_fusion_aligned_hand_held() -> None:
    homs = [_shift(-60, -40), _shift(-63, -38, angle=1.0), _shift(-57, -43, zoom=1.02)]
    photos, _ = _brackets(TIMES, homs)
    matcher = _Planar(homs)
    out = merge_exposures(photos, matcher=matcher, max_size=None)  # ty: ignore[invalid-argument-type]
    assert out.used.all()
    assert out.reference == 1
    assert out.method == "fusion"
    assert out.radiance is None
    for i in (0, 2):  # reference -> photo i pixels
        want = homs[i] @ np.linalg.inv(homs[1])
        got = out.homographies[i].numpy()
        corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
        assert np.abs(_apply(got, corners) - _apply(want, corners)).max() < 0.3
    assert out.image.shape == (3, H, W)
    assert float(out.image.min()) >= 0
    assert float(out.image.max()) <= 1
    clipped = lambda x: float(((x > 0.98) | (x < 0.02)).float().mean())  # noqa: E731
    assert clipped(out.image) < clipped(photos[2]) / 3  # detail in the highlights


def test_exposure_ghost_left_out() -> None:
    photos, _ = _brackets(TIMES)
    photos[2] = photos[2].clone()
    photos[2][:, 20:50, 30:70] = torch.tensor([0.6, 0.1, 0.1])[:, None, None]  # something moved in the long exposure
    out = merge_exposures(photos, method="hdr", align="none", device="cpu", exposures=TIMES)
    assert float(out.ghosts[2, 25:45, 35:65].float().mean()) > 0.9
    assert not out.ghosts[0].any()
    assert float(out.ghosts[2].float().mean()) < 0.2


def test_exposure_errors() -> None:
    photos, _ = _brackets(TIMES)
    for kwargs, match in [
        ({"method": "tonemap"}, "method"),
        ({"response": "gamma"}, "response"),
        ({"exposures": [1, 2]}, "3 positive"),
        ({"exposures": [1, -1, 2]}, "3 positive"),
        ({"align": "flow"}, "align"),
        ({"reference": 3}, "reference"),
    ]:
        align = kwargs.pop("align", "none")
        with pytest.raises(InputError, match=match):
            merge_exposures(photos, align=align, device="cpu", **kwargs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="pass exposures"):  # nothing well exposed in both: cannot measure
        merge_exposures([torch.zeros(3, H, W), torch.ones(3, H, W)], align="none", device="cpu")


# --- focus stacks ------------------------------------------------------------------------------------------------


def _focus_views(n: int = 3) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """A sharp view and `n` photos each sharp in one vertical band (blurred elsewhere), and the band of each pixel."""
    sharp = _texture()[:, 40 : 40 + H, 60 : 60 + W]
    band = torch.div(torch.arange(W) * n, W, rounding_mode="floor").expand(H, W)
    blurred = st.gauss(sharp[None], 2.5)[0]
    photos = [torch.where(band == k, sharp, blurred) for k in range(n)]
    return sharp, photos, band


def test_focus_stack_sharp_everywhere() -> None:
    sharp, photos, band = _focus_views()
    out = focus_stack(torch.stack(photos), align="none", device="cpu")
    assert out.reference == 1
    assert out.used.all()
    col = torch.arange(W)
    inner = band[0, (col - 6).clamp(0, W - 1)] == band[0, (col + 6).clamp(0, W - 1)]  # away from the band edges
    assert float((out.index.round()[:, inner] == band[:, inner]).float().mean()) > 0.97
    assert _psnr(out.image, sharp) > max(_psnr(p, sharp) for p in photos) + 8
    assert float(out.confidence[:, inner].median()) > 0.5


def test_focus_stack_breathing() -> None:
    """Refocusing zooms the photos a little: the similarity alignment undoes it."""
    tex = _texture()
    homs = [_shift(-60 * z, -40 * z, zoom=z) for z in (0.98, 1.0, 1.02)]
    views = _render(tex, homs)
    band = torch.div(torch.arange(W) * 3, W, rounding_mode="floor").expand(H, W)
    photos = [torch.where(band == k, v, st.gauss(v[None], 2.5)[0]) for k, v in enumerate(views)]
    out = focus_stack(photos, matcher=_Planar(homs), max_size=None)  # ty: ignore[invalid-argument-type]
    assert out.used.all()
    assert _psnr(out.image[:, 6:-6, 6:-6], views[1][:, 6:-6, 6:-6]) > 30


# --- bursts ------------------------------------------------------------------------------------------------------


def test_burst_denoises_and_keeps_movers() -> None:
    g = torch.Generator().manual_seed(3)
    clean = _texture()[:, 40 : 40 + H, 60 : 60 + W]
    frames = [(clean + 0.05 * torch.randn(clean.shape, generator=g)).clamp(0, 1) for _ in range(8)]
    frames[0] = frames[0].clone()
    frames[0][:, 10:40, 10:40] = 0.95  # a moving part in one frame
    out = merge_burst(frames, align="none", device="cpu", reference=3)
    assert out.reference == 3
    assert out.align == "none"
    assert _psnr(out.image, clean) > _psnr(frames[3], clean) + 6  # 8 frames: about 9 dB at most
    assert float(out.merged[15:35, 15:35].max()) < 7.1  # the moved frame does not count there ...
    assert float(out.merged[50:, 60:].median()) > 7.5  # ... but does elsewhere
    assert float((out.image[:, 15:35, 15:35] - 0.95).abs().mean()) > 0.2  # no ghost of it
    assert out.share[3] == 1
    assert 0.8 < float(out.share[0]) < 1


class _Flow:
    """The true flow of a whole-frame shift by `(dx, dy)` per frame index (reference -> frame)."""

    device = torch.device("cpu")

    def __init__(self, shifts: list[tuple[float, float]], ref: int) -> None:
        self.shifts, self.ref, self.batches = shifts, ref, []

    def __call__(self, a: torch.Tensor, b: torch.Tensor):
        from types import SimpleNamespace  # noqa: PLC0415

        n = a.shape[0] // 2
        self.batches.append(a.shape[0])
        flows = []
        for k in range(a.shape[0]):
            i = self._index(b[k] if k < n else a[k])
            dx, dy = self.shifts[i]
            sign = -1 if k < n else 1  # the view moves by -shift
            flows.append(torch.tensor([dx, dy]).float()[:, None, None].expand(2, *a.shape[-2:]) * sign)
        return SimpleNamespace(flow=torch.stack(flows))

    def _index(self, x: torch.Tensor) -> int:
        return int(torch.stack([(x - f).abs().mean() for f in self.frames]).argmin())


def test_burst_flow_alignment() -> None:
    tex = _texture()
    shifts = [(2.0, -1.0), (0.0, 0.0), (-3.0, 2.0)]
    frames = [tex[:, 40 + int(dy) : 40 + int(dy) + H, 60 + int(dx) : 60 + int(dx) + W] for dx, dy in shifts]
    flow = _Flow(shifts, 1)
    flow.frames = frames
    out = merge_burst(frames, flow=flow, max_size=None)  # ty: ignore[invalid-argument-type]
    assert flow.batches == [4]  # forward and backward of both pairs in one call
    inner = (slice(None), slice(6, -6), slice(6, -6))  # the 5x5 comparison sees the edge of the warped frames
    assert _psnr(out.image[inner], frames[1][inner]) > 40
    assert float(out.merged[6:-6, 6:-6].min()) > 2.9


# --- clean plates ------------------------------------------------------------------------------------------------


def _passers(n: int = 5) -> tuple[torch.Tensor, list[torch.Tensor], list[tuple[int, int]]]:
    bg = _texture()[:, 40 : 40 + H, 60 : 60 + W]
    spots = [(8 + 22 * k, 10 + 9 * k) for k in range(n)]  # a 24x18 "person" at a new place in each photo
    photos = []
    for k, (x, y) in enumerate(spots):
        p = bg.clone()
        p[:, y : y + 24, x : x + 18] = torch.tensor([0.95, 0.2 + 0.1 * k, 0.1])[:, None, None]
        photos.append(p)
    return bg, photos, spots


def test_clean_plate_removes_passers() -> None:
    bg, photos, spots = _passers()
    out = clean_plate(photos, align="none", device="cpu")
    assert _psnr(out.image, bg) > 40
    for k, (x, y) in enumerate(spots):
        truth = torch.zeros(H, W, dtype=torch.bool)
        truth[y : y + 24, x : x + 18] = True
        iou = float((out.masks[k] & truth).sum() / (out.masks[k] | truth).sum())
        assert iou > 0.6  # the mask has a margin of 2 pixels
        assert len(out.boxes[k]) == 1
        x0, y0, x1, y1 = out.boxes[k][0].tolist()
        assert abs(x0 - x) <= 3
        assert abs(y0 - y) <= 3
        assert abs(x1 - x - 18) <= 3
        assert abs(y1 - y - 24) <= 3
    assert not out.uncertain.any()
    assert int(out.coverage.min()) >= 3


def test_clean_plate_exclude_and_aligned() -> None:
    """Something that stays in most photos is only removed with `exclude`; hand-held photos are aligned first."""
    tex = _texture()
    homs = [_shift(-60 + 3 * k, -40 - 2 * k, angle=0.5 * k) for k in range(4)]
    photos = _render(tex, homs)
    bg = photos[1].clone()
    masks = torch.zeros(4, H, W)
    for k in range(3):  # a stand in the same place of the scene in photos 0-2
        corners = _apply(homs[k] @ np.linalg.inv(homs[1]), np.array([[50.0, 30.0]]))[0].round().astype(int)
        x, y = corners
        photos[k] = photos[k].clone()
        photos[k][:, y : y + 20, x : x + 20] = 0.9
        masks[k, y - 2 : y + 22, x - 2 : x + 22] = 1
    out = clean_plate(photos, matcher=_Planar(homs), max_size=None)  # ty: ignore[invalid-argument-type]
    assert float((out.image[:, 32:48, 52:68] - 0.9).abs().mean()) < 0.05  # the median keeps it
    out = clean_plate(photos, matcher=_Planar(homs), max_size=None, exclude=masks)  # ty: ignore[invalid-argument-type]
    assert _psnr(out.image[:, 30:50, 50:70], bg[:, 30:50, 50:70]) > 30
    assert out.uncertain[32:48, 52:68].all()  # only one photo shows it empty
    with pytest.raises(InputError, match="exclude"):
        clean_plate(photos, align="none", device="cpu", exclude=masks[:3])


# --- shared input handling ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("merge", [merge_exposures, focus_stack, merge_burst, clean_plate])
def test_stack_inputs(merge) -> None:
    rng = np.random.default_rng(0)
    grey = [rng.random((37, 53)).astype(np.float32) for _ in range(3)]  # odd sizes, numpy HW
    out = merge(grey, align="none", device="cpu")
    assert out.image.shape == (3, 37, 53)
    rgba = torch.rand(3, 4, 37, 53)  # a batch with alpha
    assert merge(rgba, align="none", device="cpu").image.shape == (3, 37, 53)
    with pytest.raises(InputError, match="at least 2"):
        merge([grey[0]], align="none", device="cpu")
    with pytest.raises(InputError, match="at least 2"):
        merge([], align="none", device="cpu")
    with pytest.raises(InputError, match="one size"):
        merge([grey[0], grey[1][:-1]], align="none", device="cpu")
    with pytest.raises(InputError, match="align"):
        merge(grey, align="affine", device="cpu")
    with pytest.raises(InputError, match="reference"):
        merge(grey, align="none", device="cpu", reference=True)
    with pytest.raises(InputError, match="folder"):
        merge(__file__, align="none", device="cpu")


def test_unaligned_photo_left_out() -> None:
    _sharp, photos, _ = _focus_views(4)
    homs = [np.eye(3)] * 4
    with pytest.warns(UserWarning, match="photos 3 could not be aligned"):
        out = focus_stack(photos, matcher=_Planar(homs, junk=(3,)), max_size=None)  # ty: ignore[invalid-argument-type]
    assert out.used.tolist() == [True, True, True, False]
    assert torch.isnan(out.homographies[3]).all()
    with pytest.raises(InputError, match="none of the 3 other photos"):
        focus_stack(photos, matcher=_Planar(homs, junk=(0, 2, 3)), max_size=None)  # ty: ignore[invalid-argument-type]


def test_chain_breaks_retry_reference() -> None:
    """In the focus order 0-1-2-3 (reference 1), photo 2 fails: 3 is matched with the reference directly."""
    _, photos, _ = _focus_views(4)
    homs = [np.eye(3)] * 4
    matcher = _Planar(homs, junk=(2,))
    with pytest.warns(UserWarning, match="photos 2 could"):
        out = focus_stack(photos, matcher=matcher, max_size=None)  # ty: ignore[invalid-argument-type]
    assert out.used.tolist() == [True, True, False, True]


def test_matcher_sees_scaled_photos() -> None:
    """`max_size` scales the photos for the matcher; the homographies come back in full-size pixels."""
    tex = _texture(480, 640)
    homs = [_shift(-120, -80), _shift(-126, -76, angle=1.0)]
    photos = _render(tex, homs, (2 * H, 2 * W))
    out = clean_plate(photos, matcher=_Planar(homs, scale=0.5), max_size=W)  # ty: ignore[invalid-argument-type]
    r = out.reference
    want = homs[1 - r] @ np.linalg.inv(homs[r])
    corners = np.array([[0, 0], [2 * W - 1, 2 * H - 1]], float)
    assert np.abs(_apply(out.homographies[1 - r].numpy(), corners) - _apply(want, corners)).max() < 0.6


# --- planar mosaics ----------------------------------------------------------------------------------------------


def _mosaic_views() -> tuple[torch.Tensor, list[np.ndarray], list[torch.Tensor]]:
    tex = _texture()
    homs = [
        _shift(-10, -10),
        _shift(-90, -20, angle=3.0, tilt=3e-4),
        _shift(-170, -30, angle=-2.0, zoom=1.1),
        _shift(-60, -60, tilt=-2e-4),
    ]
    return tex, homs, _render(tex, homs)


def _check_plane(out: Mosaic, homs: list[np.ndarray], tol: float) -> np.ndarray:
    """Every photo maps the texture to the same mosaic pixels; returns that texture -> mosaic homography."""
    pts = np.array([[40.0, 40.0], [200.0, 60.0], [120.0, 150.0], [250.0, 170.0]])
    first = int(np.flatnonzero(out.used.numpy())[0])
    a = out.homographies[first].numpy() @ homs[first]
    for i in np.flatnonzero(out.used.numpy()):
        b = out.homographies[i].numpy() @ homs[i]
        assert np.abs(_apply(b, pts) - _apply(a, pts)).max() < tol
    return a


@pytest.mark.parametrize("blend", ["multiband", "feather"])
def test_mosaic_of_a_plane(blend: str) -> None:
    tex, homs, photos = _mosaic_views()
    out = mosaic(photos, matcher=_Planar(homs), max_size=None, blend=blend, reference=0)  # ty: ignore[invalid-argument-type]
    assert out.used.all()
    assert out.reference == 0
    assert out.error < 0.1
    a = _check_plane(out, homs, 0.1)
    np.testing.assert_allclose(out.homographies[0].numpy()[:2, :2], np.eye(2), atol=1e-6)  # the reference's view
    want = warp_homography(tex, torch.from_numpy(a), tuple(out.mask.shape))
    inner = -tf.max_pool2d(-out.mask.float()[None, None], 7, 1, 3)[0, 0] > 0.5
    assert float((out.image - want).abs().mean(0)[inner].mean()) < 0.01
    assert out.mask.float().mean() > 0.5
    np.testing.assert_allclose(out.gains.numpy(), 1, atol=0.02)


def test_mosaic_chain_inputs_and_junk() -> None:
    _tex, homs, photos = _mosaic_views()
    rng = torch.Generator().manual_seed(5)
    photos.append(torch.rand(3, 60, 70, generator=rng))  # another size, nothing in common
    homs.append(np.eye(3))
    matcher = _Planar(homs, junk=(4,))
    with pytest.warns(UserWarning, match="photos 4 share too little"):
        out = mosaic(photos, pairs=[(0, 1), (1, 2), (0, 3), (1, 3), (3, 4)], matcher=matcher, max_size=None)  # ty: ignore[invalid-argument-type]
    assert matcher.calls == 5
    assert out.used.tolist() == [True] * 4 + [False]
    assert torch.isnan(out.homographies[4]).all()
    assert math.isnan(float(out.gains[4]))
    _check_plane(out, homs, 0.15)


def test_mosaic_scaled_photos() -> None:
    tex = _texture(480, 640)
    homs = [_shift(-20, -20), _shift(-180, -40, angle=2.0)]
    photos = _render(tex, homs, (2 * H, 2 * W))
    out = mosaic(photos, matcher=_Planar(homs, scale=0.5), max_size=W)  # ty: ignore[invalid-argument-type]
    _check_plane(out, homs, 0.6)  # the homographies map the full-size photos
    assert out.mask.shape[1] < 2 * W * 2  # the mosaic is at the working size


def test_mosaic_errors() -> None:
    _tex, homs, photos = _mosaic_views()
    matcher = _Planar(homs)
    with pytest.raises(InputError, match="at least 2"):
        mosaic(photos[:1], matcher=matcher)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="blend"):
        mosaic(photos, blend="seam", matcher=matcher)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="reference"):
        mosaic(photos, reference=4, matcher=matcher)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="no two"):
        mosaic(photos[:2], matcher=_Planar(homs, junk=(0, 1)), max_size=None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="pairs"):
        mosaic(photos, pairs=[(0, 0)], matcher=matcher)  # ty: ignore[invalid-argument-type]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mosaic(photos[:2], matcher=matcher, max_size=None)  # ty: ignore[invalid-argument-type]
