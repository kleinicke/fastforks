"""`stereo.from_photos` and its uncalibrated rectification, on synthetic two-camera scenes with exact geometry."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as tf

from fastforks._core.errors import InputError
from fastforks.matching import FundamentalMatrix, RelativePose, VerifiedMatches
from fastforks.stereo import from_photos
from fastforks.stereo.calibrated import plain_result
from fastforks.stereo.geometry import camera, rectify_uncalibrated, warp_homography
from fastforks.stereo.photos import _rig, _sample, _sample_host, _visible, _visible_host

H, W, FOCAL = 96, 128, 110.0
K = np.array([[FOCAL, 0, (W - 1) / 2], [0, FOCAL, (H - 1) / 2], [0, 0, 1]])


def rotation(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def scene(centre: tuple[float, float, float], rot: np.ndarray, n: int = 300, seed: int = 0) -> tuple:
    """Points at depths 3..6 seen by camera 1 at the origin and camera 2 at `centre` (`X2 = R X1 + t`)."""
    rng = np.random.default_rng(seed)
    px = np.c_[rng.uniform(5, W - 5, n), rng.uniform(5, H - 5, n), np.ones(n)]
    x = (np.linalg.inv(K) @ px.T).T * rng.uniform(3, 6, n)[:, None]
    t = -rot @ np.asarray(centre)
    q = (K @ (x @ rot.T + t).T).T
    p2 = q[:, :2] / q[:, 2:]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    f = np.linalg.inv(K).T @ tx @ rot @ np.linalg.inv(K)
    return torch.from_numpy(px[:, :2]).float(), torch.from_numpy(p2).float(), torch.from_numpy(f / np.linalg.norm(f)), t


def rectified(h: torch.Tensor, p: torch.Tensor) -> np.ndarray:
    q = np.c_[p.double().numpy(), np.ones(len(p))] @ h.numpy().T
    return q[:, :2] / q[:, 2:]


@pytest.mark.parametrize(
    ("centre", "rot", "mirrored"),
    [
        ((0.2, 0.0, 0.0), rotation(0.0), False),
        ((0.2, 0.02, 0.03), rotation(0.08, 0.03, -0.05), False),
        ((-0.2, 0.01, -0.02), rotation(-0.06, 0.02, 0.04), True),  # second photo taken left of the first
        ((0.01, 0.2, 0.0), rotation(0.0, 0.03), False),  # a vertical move rectifies too
    ],
)
def test_rectify_uncalibrated_aligns_rows(centre: tuple, rot: np.ndarray, *, mirrored: bool) -> None:
    p1, p2, f, _ = scene(centre, rot)
    h1, h2, (h, w), flip = rectify_uncalibrated(f, p1, p2, (H, W))
    assert h1.dtype == h2.dtype == torch.float64
    assert flip == mirrored
    r1, r2 = rectified(h1, p1), rectified(h2, p2)
    assert np.abs(r1[:, 1] - r2[:, 1]).max() < 1e-3 * max(h, w)  # matches on one row
    d = r1[:, 0] - r2[:, 0]
    assert (d > 0).mean() >= 0.97  # all but the lowest percentiles are positive
    assert np.percentile(d, 2) == pytest.approx(0.02 * w, abs=0.05)
    assert 0.3 < h * w / (H * W) < 3  # about the photo's area
    corners = torch.tensor([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], dtype=torch.float32)
    box = rectified(h1, corners)
    assert box.min() > -1.5
    assert box[:, 0].max() < w + 0.5
    assert box[:, 1].max() < h + 0.5


def test_rectify_uncalibrated_matches_opencv_rows() -> None:
    cv2 = pytest.importorskip("cv2")
    p1, p2, f, _ = scene((0.2, 0.02, 0.03), rotation(0.08, 0.03, -0.05))
    ok, c1, c2 = cv2.stereoRectifyUncalibrated(p1.numpy(), p2.numpy(), f.numpy(), (W, H))
    assert ok
    ours = rectified(rectify_uncalibrated(f, p1, p2, (H, W))[0], p1)
    theirs = rectified(torch.from_numpy(c1), p1)
    # both rectify exactly; the row spread of ours is no worse than OpenCV's
    r2 = rectified(rectify_uncalibrated(f, p1, p2, (H, W))[1], p2)
    t2 = rectified(torch.from_numpy(c2), p2)
    assert np.abs(ours[:, 1] - r2[:, 1]).max() <= np.abs(theirs[:, 1] - t2[:, 1]).max() + 1e-3


@pytest.mark.parametrize("centre", [(0.0, 0.0, 0.3), (0.05, 0.02, 0.3)])
def test_forward_motion_is_refused(centre: tuple) -> None:
    p1, p2, f, _ = scene(centre, rotation(0.0))
    with pytest.raises(InputError, match="forward"):
        rectify_uncalibrated(f, p1, p2, (H, W))


def numpy_warp(image: np.ndarray, h: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Reference: inverse-map every output pixel, bilinear with zeros outside."""
    c, hi, wi = image.shape
    out = np.zeros((c, *size))
    inv = np.linalg.inv(h)
    for y in range(size[0]):
        for x in range(size[1]):
            q = inv @ [x, y, 1]
            u, v = q[0] / q[2], q[1] / q[2]
            x0, y0 = math.floor(u), math.floor(v)
            for yy, wy in ((y0, 1 - (v - y0)), (y0 + 1, v - y0)):
                for xx, wx in ((x0, 1 - (u - x0)), (x0 + 1, u - x0)):
                    if 0 <= yy < hi and 0 <= xx < wi:
                        out[:, y, x] += wy * wx * image[:, yy, xx]
    return out


def test_warp_homography_matches_numpy() -> None:
    gen = torch.Generator().manual_seed(0)
    image = torch.rand(2, 17, 23, generator=gen)
    h = torch.tensor([[0.9, 0.1, 2.0], [-0.05, 1.1, -1.5], [1e-3, -2e-3, 1.0]], dtype=torch.float64)
    got = warp_homography(image, h, (15, 21))
    assert got.shape == (2, 15, 21)
    assert got.dtype == image.dtype
    ref = numpy_warp(image.double().numpy(), h.numpy(), (15, 21))
    np.testing.assert_allclose(got.numpy(), ref, atol=1e-5)
    batch = warp_homography(
        torch.stack((image, image.flip(0))), torch.stack((h, torch.eye(3, dtype=h.dtype))), (15, 21)
    )
    assert torch.allclose(batch[0], got)
    assert torch.allclose(batch[1], image.flip(0)[:, :15, :21], atol=1e-6)


def test_warp_homography_bad_shapes() -> None:
    with pytest.raises(InputError, match="homographies"):
        warp_homography(torch.zeros(3, 8, 8), torch.eye(3).expand(2, 3, 3), (8, 8))


@pytest.mark.mlx
def test_host_warp_and_sample_match_torch() -> None:
    """The NumPy warp, coverage test and read-back of the torch-free path give the bits of the torch ones."""
    pytest.importorskip("mlx.core")
    from fastforks.stereo.geometry.homography import warp_and_cover_host, warp_host  # noqa: PLC0415

    gen = torch.Generator().manual_seed(1)
    image = torch.rand(3, 37, 53, generator=gen) * 2 - 0.5
    h = torch.tensor([[0.9, 0.1, 2.0], [-0.05, 1.1, -1.5], [1e-3, -2e-3, 1.0]], dtype=torch.float64)
    for size in ((41, 47), (1, 1)):  # MLX binds the buffers of a tiny grid differently
        want = warp_homography(image, h, size)
        cover = warp_homography(torch.ones_like(image[:1]), h, size)
        np.testing.assert_array_equal(warp_host(image.numpy(), h.numpy(), size), want.numpy())
        got, seen = warp_and_cover_host(image.numpy(), h.numpy(), size)
        np.testing.assert_array_equal(got, want.numpy())
        np.testing.assert_array_equal(seen, cover.numpy())
    batch = torch.stack((image, image.flip(0)))
    homs = torch.stack((h, torch.eye(3, dtype=h.dtype)))
    np.testing.assert_array_equal(
        warp_host(batch.numpy(), homs.numpy(), (20, 30)), warp_homography(batch, homs, (20, 30)).numpy()
    )
    d = torch.rand(37, 53, generator=gen) * 30 - 5
    d[::5, ::3] = torch.nan
    cover = warp_homography(torch.ones(1, 37, 53), h, (37, 53))
    np.testing.assert_array_equal(_visible_host(d.numpy(), cover.numpy()), _visible(d, cover).numpy())
    np.testing.assert_array_equal(
        _sample_host(d.numpy(), h.numpy(), (44, 31)), _sample(d, h, (44, 31)).numpy()
    )  # the disparity and the confidence are read back this way


def verified(p1: torch.Tensor, p2: torch.Tensor, geometry: object) -> VerifiedMatches:
    n = len(p1)
    return VerifiedMatches(p1, p2, torch.ones(n), torch.ones(n, dtype=torch.bool), geometry)


def pose(rot: np.ndarray, t: np.ndarray) -> RelativePose:
    unit = t / np.linalg.norm(t)
    return RelativePose(
        torch.from_numpy(rot).float(), torch.from_numpy(unit).float(), torch.eye(3), None, torch.tensor(data=True)
    )


def test_rig_puts_the_second_camera_on_the_right_or_swaps() -> None:
    cams = [camera("pinhole", W, H, FOCAL, FOCAL, (W - 1) / 2, (H - 1) / 2)] * 2
    rot = rotation(0.05)
    for sign, flipped in ((1, False), (-1, True)):
        p1, p2, _, t = scene((0.2 * sign, 0.01, 0.0), rot)
        rig, swapped = _rig(verified(p1, p2, pose(rot, t)), cams, baseline=0.5)
        assert swapped == flipped
        r, tt = np.asarray(rig.R, dtype=np.float64), np.asarray(rig.T, dtype=np.float64).ravel()
        assert np.linalg.norm(tt) == pytest.approx(0.5, rel=1e-5)
        assert (-r.T @ tt)[0] > 0  # the rig's right camera is on +x
    p1, p2, _, t = scene((0.0, 0.0, 0.3), rot)
    with pytest.raises(InputError, match="forward"):
        _rig(verified(p1, p2, pose(rot, t)), cams, baseline=1.0)


class FakeMatcher:
    """Returns the given verified matches."""

    def __init__(self, v: VerifiedMatches) -> None:
        self.v = v

    def __call__(self, a: torch.Tensor, b: torch.Tensor, **_: object) -> SimpleNamespace:
        self.shapes = (a.shape, b.shape)
        return SimpleNamespace(verify=lambda *_: self.v)


class BlockMatcher:
    """A tiny stereo model: SAD block matching along rows with a parabola fit, disparities 0..`dmax`."""

    device = torch.device("cpu")

    def __init__(self, dmax: int = 24) -> None:
        self.dmax = dmax
        self.calls: list[dict] = []

    def __call__(self, left: torch.Tensor, right: torch.Tensor, **kwargs: object) -> object:
        self.calls.append(kwargs)
        g1, g2 = left.mean(0), right.mean(0)
        costs = []
        for d in range(self.dmax + 1):
            shifted = tf.pad(g2, (d, 0), value=float("nan"))[:, : g2.shape[1]]
            c = (g1 - shifted).abs().nan_to_num(1.0)
            costs.append(tf.avg_pool2d(c[None, None], 7, 1, 3, count_include_pad=False)[0, 0])
        cost = torch.stack(costs)
        i = cost.argmin(0).clamp(1, self.dmax - 1)
        c0, c1, c2 = (cost.gather(0, (i + o)[None])[0] for o in (-1, 0, 1))
        sub = 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2).clamp_min(1e-9)
        return plain_result(i + sub.clamp(-0.5, 0.5), None, {}, "block", "portable", device=self.device)


def textured_plane_pair(yaw: float) -> tuple:
    """Photo 1 of a fronto-parallel textured plane at depth 4 and photo 2 from 0.3 to the right, turned by `yaw`."""
    gen = torch.Generator().manual_seed(3)
    texture = tf.interpolate(torch.rand(1, 3, H // 4, W // 4, generator=gen), (H, W), mode="bicubic")[0].clamp(0, 1)
    rot = rotation(yaw)
    t = -rot @ np.array([0.3, 0.0, 0.0])
    n, depth = np.array([0.0, 0.0, 1.0]), 4.0
    plane = K @ (rot + np.outer(t, n) / depth) @ np.linalg.inv(K)  # x2 ~ plane x1
    second = warp_homography(texture, torch.from_numpy(plane), (H, W))
    return texture, second, plane, rot, t


def test_from_photos_uncalibrated_end_to_end() -> None:
    first, second, plane, rot, t = textured_plane_pair(0.03)
    ys, xs = torch.meshgrid(torch.arange(10, H - 10, 6.0), torch.arange(10, W - 30, 6.0), indexing="ij")
    p1 = torch.stack((xs.ravel(), ys.ravel()), 1)
    q = np.c_[p1.double().numpy(), np.ones(len(p1))] @ plane.T
    p2 = torch.from_numpy(q[:, :2] / q[:, 2:]).float()
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    f = torch.from_numpy(np.linalg.inv(K).T @ tx @ rot @ np.linalg.inv(K))
    v = verified(p1, p2, FundamentalMatrix(f, torch.ones(len(p1), dtype=torch.bool), torch.tensor(data=True)))
    net = BlockMatcher()
    r = from_photos(first, second, model=net, matcher=FakeMatcher(v), max_size=None)
    assert r.rig is None
    assert not r.flipped
    assert r.scale == 1.0
    assert r.image.shape == (3, H, W)
    d = r.stereo.disparity
    assert d.shape == (H, W)
    # every first-photo pixel's rectified match, mapped back into photo 2, is its true match on the plane
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    x1 = torch.stack((xx, yy, torch.ones_like(xx)), -1).reshape(-1, 3)
    rect = x1 @ r.H1.T
    rect = rect[:, :2] / rect[:, 2:]
    match = torch.cat((rect[:, :1] - d.double().reshape(-1, 1), rect[:, 1:], torch.ones_like(rect[:, :1])), 1)
    back = match @ torch.linalg.inv(r.H2).T
    truth = x1 @ torch.from_numpy(plane).T
    err = (back[:, :2] / back[:, 2:] - truth[:, :2] / truth[:, 2:]).norm(dim=1).reshape(H, W)
    seen = d.isfinite()
    assert seen.float().mean() > 0.6  # the part of photo 1 that photo 2 sees (minus the borders)
    inner = seen.clone()
    inner[:8], inner[-8:], inner[:, :8], inner[:, -8:] = False, False, False, False
    assert float(err[inner].median()) < 0.3


def test_from_photos_calibrated_swaps_a_left_second_photo() -> None:
    first, second, _, rot, _ = textured_plane_pair(0.0)
    for sign, views in ((1, "left"), (-1, "right")):
        p1, p2, _, tt = scene((0.3 * sign, 0.0, 0.0), rot)
        net = BlockMatcher()
        r = from_photos(
            first, second, k1=K, baseline=0.3, model=net, matcher=FakeMatcher(verified(p1, p2, pose(rot, tt)))
        )
        assert r.flipped == (sign < 0)
        assert net.calls[0]["views"] == views
        assert net.calls[0]["rig"] is r.rig
        assert r.H1 is None


def test_from_photos_errors() -> None:
    first, second, *_ = textured_plane_pair(0.0)
    few = verified(torch.rand(10, 2), torch.rand(10, 2), FundamentalMatrix(torch.eye(3), None, torch.tensor(data=True)))
    with pytest.raises(InputError, match="share too little"):
        from_photos(first, second, model=BlockMatcher(), matcher=FakeMatcher(few))
    with pytest.raises(InputError, match="baseline"):
        from_photos(first, second, baseline=0.0, model=BlockMatcher(), matcher=FakeMatcher(few))
    with pytest.raises(InputError, match="k2 needs k1"):
        from_photos(first, second, k2=K, model=BlockMatcher(), matcher=FakeMatcher(few))
    with pytest.raises(InputError, match="intrinsics matrix"):
        from_photos(first, second, k1=np.eye(2), model=BlockMatcher(), matcher=FakeMatcher(few))
    with pytest.raises(InputError, match="one pair"):
        from_photos(
            first.expand(2, -1, -1, -1), second.expand(2, -1, -1, -1), model=BlockMatcher(), matcher=FakeMatcher(few)
        )


def test_from_photos_resizes_to_max_size() -> None:
    first, second, _, rot, _ = textured_plane_pair(0.0)
    p1, p2, _, tt = scene((0.3, 0.0, 0.0), rot)
    match = FakeMatcher(verified(p1 * 0.5, p2 * 0.5, pose(rot, tt)))
    r = from_photos(first, second, k1=K, model=BlockMatcher(), matcher=match, max_size=W // 2)
    assert r.scale == 0.5
    assert match.shapes[0] == (3, H // 2, W // 2)
    assert r.rig.left.width == W // 2
    assert r.rig.left.fx == pytest.approx(FOCAL / 2)
