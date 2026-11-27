"""`depth.measure` on ray-cast synthetic scenes: a camera looking down at a floor with a box and a flat sheet."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.depth import DepthResult, measure
from fastforks.stereo import geometry as g
from fastforks.stereo.calibrated import make_view

W, H, F = 320, 240, 300.0
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
C = np.array([0.0, -2.5, 2.0])  # camera centre, world z up, floor z = 0
BOX = {"centre": np.array([0.1, 0.2]), "size": np.array([0.8, 0.5, 0.4]), "turn": math.radians(25)}
WALL = 0.62  # a wall behind the box at world y = WALL: it fills the ring above the box
SHEET = {"centre": np.array([-0.6, -0.4]), "size": np.array([0.6, 0.4]), "turn": math.radians(-10)}


def _look_at() -> np.ndarray:
    z = -C / np.linalg.norm(C)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(z, x), z))  # rows: camera axes in world (x right, y down, z forward)


R = _look_at()


def _turn(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera-frame points `[H, W, 3]`, the box mask and the sheet mask (ray-cast, exact)."""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.stack((xs, ys, np.ones_like(xs)), -1) @ np.linalg.inv(K).T @ R  # world ray directions
    t_floor = -C[2] / d[..., 2]
    hit = C + t_floor[..., None] * d
    wall = hit[..., 1] > WALL
    hit[wall] = C + ((WALL - C[1]) / d[wall, 1])[:, None] * d[wall]
    rot = _turn(BOX["turn"])
    o = np.r_[(C[:2] - BOX["centre"]) @ rot, C[2]]  # ray in the box frame
    v = np.concatenate((d[..., :2] @ rot, d[..., 2:]), -1)
    lo = np.array([-BOX["size"][0] / 2, -BOX["size"][1] / 2, 0])
    hi = np.array([BOX["size"][0] / 2, BOX["size"][1] / 2, BOX["size"][2]])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / v, (hi - o) / v
    near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    box = (near <= far) & (near > 0)
    hit[box] = C + near[box, None] * d[box]
    local = (hit[..., :2] - SHEET["centre"]) @ _turn(SHEET["turn"])
    sheet = ~box & (np.abs(local) <= SHEET["size"] / 2).all(-1)
    return ((hit - C) @ R.T).astype(np.float32), box, sheet


def _cloud(points: np.ndarray) -> g.PointCloud:
    p = torch.from_numpy(points)
    return g.PointCloud(p, p.isfinite().all(-1), None)


def _up() -> torch.Tensor:
    return torch.from_numpy(R @ [0, 0, 1.0]).float()  # the floor normal towards the camera, camera frame


def test_box_on_the_floor() -> None:
    points, box, _ = _scene()
    m = measure(_cloud(points), box, erode=0)
    assert m.plane is not None
    assert float(m.plane.normal @ _up()) > 0.999
    assert float(m.plane.offset) == pytest.approx(2.0, rel=0.01)  # camera height
    size = BOX["size"]
    assert m.length == pytest.approx(size[0], rel=0.03)
    assert m.width == pytest.approx(size[1], rel=0.03)
    assert m.height == pytest.approx(size[2], rel=0.02)
    assert m.volume == pytest.approx(size.prod(), rel=0.05)
    assert m.box is not None
    assert float(m.box.axes[2] @ _up()) > 0.999
    assert m.mask is not None
    assert m.camera_distance == pytest.approx(float(np.median(np.linalg.norm(points[box], axis=1))), rel=1e-4)


@pytest.mark.parametrize("noise", [0.002, 0.005, 0.01])
def test_volume_is_unbiased_under_depth_noise(noise: float) -> None:
    """Depth noise tilts the side-wall patches both ways: it must cancel in the volume, not add up."""
    points, box, _ = _scene()
    gen = np.random.default_rng(0)
    noisy = points * (1 + noise * gen.standard_normal(points.shape[:2]))[..., None].astype(np.float32)
    m = measure(_cloud(noisy), box, erode=0)
    assert m.volume == pytest.approx(BOX["size"].prod(), rel=0.03)


def test_flat_sheet_area_and_no_plane() -> None:
    points, _, sheet = _scene()
    m = measure(_cloud(points), sheet, erode=0)
    assert m.area == pytest.approx(SHEET["size"].prod(), rel=0.03)
    assert m.length == pytest.approx(SHEET["size"][0], rel=0.04)
    assert m.height == pytest.approx(0, abs=0.01)
    bare = measure(_cloud(points), sheet, erode=0, plane=None)
    assert bare.plane is None
    assert bare.height is None
    assert bare.volume is None
    assert bare.area == pytest.approx(m.area)


def test_given_plane_matches_auto() -> None:
    points, box, _ = _scene()
    floor = g.fit_plane(torch.from_numpy(points), threshold=0.01, mask=torch.from_numpy(~box))
    a = measure(_cloud(points), box, erode=0)
    b = measure(_cloud(points), box, erode=0, plane=floor)
    assert b.height == pytest.approx(a.height, rel=0.01)
    assert b.volume == pytest.approx(a.volume, rel=0.01)


def test_erosion_removes_flying_pixels() -> None:
    points, box, _ = _scene()
    t = torch.from_numpy(box)
    edge = (torch.nn.functional.max_pool2d(t[None, None].float(), 3, 1, 1)[0, 0] > 0) & ~t
    flying = points.copy()
    flying[edge.numpy()] *= 0.93  # mixed depth between the box edge and the floor behind it
    region = edge.numpy() | box
    raw = measure(_cloud(flying), region, erode=0)
    clean = measure(_cloud(flying), region, erode=2)
    size = BOX["size"]
    assert abs(clean.length - size[0]) < abs(raw.length - size[0])
    assert clean.length == pytest.approx(size[0], rel=0.05)
    assert clean.height == pytest.approx(size[2], rel=0.03)


def test_distances_between_pixels() -> None:
    points, _, _ = _scene()
    pairs = np.array([[[20, 200], [300, 210]], [[160, 30], [161, 230]], [[-5, 0], [10, 10]]], dtype=np.float64)
    m = measure(_cloud(points), between=pairs)
    p = points[pairs[:2, :, 1].astype(int), pairs[:2, :, 0].astype(int)]
    want = np.linalg.norm(p[:, 0] - p[:, 1], axis=-1)
    np.testing.assert_allclose(m.distances[:2].numpy(), want, rtol=1e-6)
    assert math.isnan(float(m.distances[2]))  # outside the image
    assert m.mask is None
    assert m.length is None


def _depth_result(points: np.ndarray, *, with_points: bool, kind: str = "metric") -> DepthResult:
    p = torch.from_numpy(points)
    fields = dict.fromkeys(DepthResult.__dataclass_fields__)
    fields |= {
        "depth": p[..., 2].clone(),
        "points": p if with_points else None,
        "intrinsics": torch.from_numpy(K).float(),
        "extras": {},
        "kind": kind,
        "model": "m",
        "backend": "portable",
    }
    fields.pop("options")
    return DepthResult(**fields)  # ty: ignore[invalid-argument-type]


def test_depth_result_sources_and_the_relative_warning() -> None:
    points, box, _ = _scene()
    ref = measure(_cloud(points), box, erode=0)
    for with_points in (True, False):
        m = measure(_depth_result(points, with_points=with_points), box, erode=0)
        assert m.height == pytest.approx(ref.height, rel=1e-4)
        assert m.volume == pytest.approx(ref.volume, rel=1e-3)
    with pytest.warns(UserWarning, match="only relative"):
        measure(_depth_result(points, with_points=True, kind="scale_invariant"), box)


def test_model_runs_on_a_photo() -> None:
    points, box, _ = _scene()
    seen = {}

    def fake(image: object, *, intrinsics: object = None) -> DepthResult:
        seen["image"], seen["intrinsics"] = image, intrinsics
        return _depth_result(points, with_points=True)

    m = measure("photo.jpg", box, model=fake, intrinsics=K)  # ty: ignore[invalid-argument-type]
    assert seen["image"] == "photo.jpg"
    assert seen["intrinsics"] is K
    assert m.depth is not None
    assert m.height == pytest.approx(BOX["size"][2], rel=0.03)


def test_stereo_view_source() -> None:
    """A calibrated stereo view: points along the original camera's rays from `depth()`."""
    left = g.camera("pinhole", W, H, F, F, K[0, 2], K[1, 2])
    rig = g.StereoRig(left, left, np.eye(3), np.array([-0.1, 0.0, 0.0]))
    rect = g.rectify(rig, alpha=0)
    disparity = torch.full(rect.size, float(rect.rectified.f * 0.1 / 2.0))  # a wall at depth 2
    view = make_view("left", {"disparity": disparity, "confidence": None}, rect)
    pair = [[[20, 120], [299, 120]]]
    assert float(measure(view, between=pair).distances[0]) == pytest.approx(2.0 * 279 / F, rel=0.01)
    flat = make_view("left", {"disparity": disparity, "confidence": None}, rect.rectified)  # already rectified
    assert float(measure(flat, between=pair).distances[0]) == pytest.approx(2.0 * 279 / rect.rectified.f, rel=1e-4)


def test_errors() -> None:
    points, box, _ = _scene()
    cloud = _cloud(points)
    with pytest.raises(InputError, match="mask"):
        measure(cloud)
    with pytest.raises(InputError, match=r"\[H, W\]"):
        measure(cloud, box[:-1])
    with pytest.raises(InputError, match="object pixels"):
        measure(cloud, np.zeros_like(box))
    with pytest.raises(InputError, match="between"):
        measure(cloud, between=[[1, 2]])
    with pytest.raises(InputError, match="erode"):
        measure(cloud, box, erode=-1)
    with pytest.raises(InputError, match="plane"):
        measure(cloud, box, plane="floor")  # ty: ignore[invalid-argument-type]
    with pytest.warns(UserWarning, match="no support plane"):
        assert measure(cloud, np.ones_like(box)).plane is None  # no ring left around the mask
