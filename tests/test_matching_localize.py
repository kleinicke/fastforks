"""`matching.read_colmap_model` (binary + text) and `matching.Localizer` on a synthetic scene with a known pose."""

from __future__ import annotations

import importlib
import struct
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks._core.errors import InputError
from fastforks.matching import Localizer, localize, read_colmap_model
from fastforks.matching.localize import _unturn

localize_module = importlib.import_module("fastforks.matching.localize")  # `matching.localize` is the function

if TYPE_CHECKING:
    from pathlib import Path

W, H, F = 640, 480, 500.0
RNG = np.random.default_rng(0)
POINTS = RNG.uniform([-2, -1.5, 4], [2, 1.5, 8], (400, 3))  # world points in front of all cameras
POINT_IDS = np.arange(400) * 3 + 7  # not 0..N-1: the lookup must use the ids


def _rot(yaw: float, pitch: float) -> np.ndarray:
    y, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return ry @ rx


def _quat(r: np.ndarray) -> tuple[float, float, float, float]:
    w = np.sqrt(max(0.0, 1 + np.trace(r))) / 2
    return w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)


POSES = {"a.png": (_rot(-4, 2), np.array([0.3, 0, 0])), "b.png": (_rot(3, -2), np.array([-0.2, 0.1, 0.1]))}
QUERY = (_rot(1, 1), np.array([0.05, -0.05, 0.2]))
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])


def _project(r: np.ndarray, t: np.ndarray, k: np.ndarray = K) -> np.ndarray:
    x = POINTS @ r.T + t
    return x[:, :2] / x[:, 2:] * np.diag(k)[:2] + k[:2, 2]


def _write(folder: Path, *, binary: bool, file_scale: float = 0.5) -> None:
    """A PINHOLE camera, two images observing every point (plus one keypoint without a point), the points."""
    sparse = folder / "sparse" / "0"
    sparse.mkdir(parents=True)
    params = (F, F, (W - 1) / 2 + 0.5, (H - 1) / 2 + 0.5)  # COLMAP's pixel-corner origin
    obs = {n: np.concatenate([_project(*p) + 0.5, [[5.0, 5.0]]]) for n, p in POSES.items()}
    ids = np.concatenate([POINT_IDS, [-1]])
    if binary:
        (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, W, H, *params))
        b = struct.pack("<Q", len(POSES))
        for i, (name, (r, t)) in enumerate(POSES.items(), 1):
            b += struct.pack("<i4d3di", i, *_quat(r), *t, 1) + name.encode() + b"\0" + struct.pack("<Q", len(ids))
            b += b"".join(struct.pack("<ddq", x, y, int(j)) for (x, y), j in zip(obs[name], ids, strict=True))
        (sparse / "images.bin").write_bytes(b)
        p = struct.pack("<Q", len(POINTS))
        for j, (pid, xyz) in enumerate(zip(POINT_IDS, POINTS, strict=True)):
            p += struct.pack("<Q3d3BdQ", int(pid), *xyz, 10, 20, 30, 0.5, 2) + struct.pack("<iiii", 1, j, 2, j)  # ty: ignore[not-iterable]
        (sparse / "points3D.bin").write_bytes(p)
    else:
        (sparse / "cameras.txt").write_text("# comment\n1 PINHOLE {} {} {} {} {} {}\n".format(W, H, *params))
        lines = ["# images"]
        for i, (name, (r, t)) in enumerate(POSES.items(), 1):
            lines.append(" ".join(map(str, [i, *_quat(r), *t, 1, name])))
            pairs = zip(obs[name], ids, strict=True)
            lines.append(" ".join(f"{float(x)!r} {float(y)!r} {int(j)}" for (x, y), j in pairs))
        (sparse / "images.txt").write_text("\n".join(lines) + "\n")
        pts = [
            f"{pid} {float(x)!r} {float(y)!r} {float(z)!r} 10 20 30 0.5 1 {j} 2 {j}"
            for j, (pid, (x, y, z)) in enumerate(zip(POINT_IDS, POINTS, strict=True))  # ty: ignore[not-iterable]
        ]
        (sparse / "points3D.txt").write_text("\n".join(pts) + "\n")
    (folder / "images").mkdir()
    size = (round(W * file_scale), round(H * file_scale))
    for name in POSES:
        Image.new("RGB", size, (90, 90, 90)).save(folder / "images" / name)


@pytest.mark.parametrize("binary", [True, False])
def test_read_colmap_model(tmp_path: Path, *, binary: bool) -> None:
    _write(tmp_path, binary=binary)
    model = read_colmap_model(tmp_path)  # the scene folder: finds sparse/0
    assert model.path == tmp_path / "sparse" / "0"
    cam = model.cameras[1]
    assert (cam.width, cam.height, cam.fx, cam.cx, cam.cy) == (W, H, F, (W - 1) / 2, (H - 1) / 2)
    a = model.images[1]
    assert a.name == "a.png"
    assert a.camera_id == 1
    np.testing.assert_allclose(a.world_to_cam[:3, :3], POSES["a.png"][0], atol=1e-12)
    np.testing.assert_allclose(a.world_to_cam[:3, 3], POSES["a.png"][1])
    np.testing.assert_allclose(a.points2d[:-1], _project(*POSES["a.png"]), atol=1e-9)  # back to pixel centres at 0
    assert a.point3d_ids[-1] == -1
    np.testing.assert_array_equal(model.point_ids, POINT_IDS)
    np.testing.assert_allclose(model.points, POINTS)
    assert model.colors[0].tolist() == [10, 20, 30]
    xyz, found = model.xyz(a.point3d_ids)
    assert found[:-1].all()
    assert not found[-1]
    np.testing.assert_allclose(xyz[:-1], POINTS)
    assert np.isnan(xyz[-1]).all()


def test_read_colmap_model_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="no COLMAP model"):
        read_colmap_model(tmp_path)
    _write(tmp_path, binary=True)
    images = tmp_path / "sparse" / "0" / "images.bin"
    images.write_bytes(images.read_bytes()[:100])
    with pytest.raises(InputError, match="truncated"):
        read_colmap_model(tmp_path)
    cameras = tmp_path / "sparse" / "0" / "cameras.bin"
    cameras.write_bytes(cameras.read_bytes()[:30])
    with pytest.raises(InputError, match=r"truncated or malformed cameras\.bin"):
        read_colmap_model(tmp_path)


class _Matcher:
    """Matches the query with each reference exactly at the true projections (plus 25 % random outliers)."""

    sparse = True

    def __init__(self, k_query: np.ndarray) -> None:
        self.query = _project(*QUERY, k_query)

    def match_pairs(self, images, pairs):
        rng = np.random.default_rng(1)
        for _, j in pairs:
            name = images[j].name
            ref = (_project(*POSES[name]) + 0.5) * 0.5 - 0.5  # in pixels of the half-size file
            q = self.query.copy()
            bad = rng.random(len(q)) < 0.25
            q[bad] = rng.uniform(0, [W, H], (int(bad.sum()), 2))
            pq, pr = torch.from_numpy(q).float(), torch.from_numpy(ref).float()
            yield SimpleNamespace(matches=lambda pq=pq, pr=pr: (pq, pr))


def _check(pose, r: np.ndarray, t: np.ndarray, deg: float = 0.05, atol: float = 2e-3) -> None:
    assert pose.ok
    assert pose.num_inliers >= 0.6 * len(POINTS)
    angle = np.degrees(np.arccos(np.clip((np.trace(pose.R.T @ r) - 1) / 2, -1, 1)))
    assert angle < deg
    np.testing.assert_allclose(pose.center, -r.T @ t, atol=atol)


def test_localizer_known_pose(tmp_path: Path) -> None:
    _write(tmp_path, binary=True)
    query = np.zeros((H, W, 3), np.uint8)
    loc = Localizer(tmp_path / "sparse" / "0", matcher=_Matcher(K), retrieval=None, mode="portable")
    assert [r.name for r in loc.references] == ["a.png", "b.png"]
    pose = loc(query, threshold=2.0)  # the model camera (same aspect)
    assert pose.intrinsics == "model camera 1"
    np.testing.assert_allclose(pose.K, K)
    _check(pose, *QUERY)
    assert pose.references == ["a.png", "b.png"]
    assert pose.reference_matches == [len(POINTS)] * 2  # every match lands on its keypoint (outliers in the query)
    assert len(pose.points2d) < 1.5 * len(POINTS)  # the correct (pixel, point) matches of the second come again
    d = pose.to_dict()
    assert d["ok"]
    assert d["num_inliers"] == pose.num_inliers
    np.testing.assert_allclose(pose.cam_to_world[:3, 3], pose.center)


def test_localizer_given_and_guessed_intrinsics(tmp_path: Path) -> None:
    _write(tmp_path, binary=False)
    k2 = np.array([[700.0, 0, 200], [0, 700, 150], [0, 0, 1]])
    pose = localize(np.zeros((300, 400, 3), np.uint8), tmp_path, matcher=_Matcher(k2), retrieval=None, K=k2,
                    mode="portable", threshold=2.0)  # fmt: skip
    assert pose.intrinsics == "given"
    _check(pose, *QUERY)
    f3 = 1.2 * 2**-0.5 * 400  # a wide lens on a 2:1 photo (no model camera has it): far from the 1.2 x 400 default
    k3 = np.array([[f3, 0, 199.5], [0, f3, 99.5], [0, 0, 1]])
    pose = localize(np.zeros((200, 400, 3), np.uint8), tmp_path, matcher=_Matcher(k3), retrieval=None,
                    mode="portable", threshold=2.0)  # fmt: skip
    assert pose.intrinsics == "guess"
    np.testing.assert_allclose(pose.K, k3)
    _check(pose, *QUERY)


def test_localizer_no_pose_and_errors(tmp_path: Path) -> None:
    _write(tmp_path, binary=True)
    m = _Matcher(K)
    m.query = np.random.default_rng(2).uniform(0, [W, H], m.query.shape)  # all wrong
    pose = Localizer(tmp_path, matcher=m, retrieval=None, mode="portable")(np.zeros((H, W, 3), np.uint8))
    assert not pose.ok
    np.testing.assert_array_equal(pose.R, np.eye(3))
    with pytest.raises(InputError, match=r"has no a\.png"):
        Localizer(tmp_path / "sparse" / "0", tmp_path / "nowhere", matcher=m, retrieval=None)
    with pytest.raises(InputError, match="unknown options"):
        localize(np.zeros((H, W, 3), np.uint8), tmp_path, matcher=m, retrieval=None, radius_px=3)
    with pytest.raises(InputError, match="one photo"):
        Localizer(tmp_path, matcher=m, retrieval=None)(torch.zeros(2, 3, H, W))


def test_localizer_zoomed_query_finds_the_focal_length(tmp_path: Path) -> None:
    """A centre zoom of 1.25 (off the 9 % grid): the model camera's focal length scaled by the search, no K."""
    _write(tmp_path, binary=True)
    kz = K * np.array([1.25, 1.25, 1])  # fx, fy
    loc = Localizer(tmp_path, matcher=_Matcher(kz), retrieval=None, mode="portable")
    pose = loc(np.zeros((H, W, 3), np.uint8), threshold=2.0)
    assert pose.intrinsics == "model camera 1"
    np.testing.assert_allclose(pose.K, kz, rtol=3e-3)  # the last step: 0.55 %
    _check(pose, *QUERY, deg=0.1, atol=0.01)


def test_localizer_keeps_the_model_focal_length_on_noise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Noisy matches whose cost minimum lies 0.5 % off the model camera: its own focal length is kept."""
    _write(tmp_path, binary=True)
    m = _Matcher(K * np.array([1.005, 1.005, 1]))
    m.query += np.random.default_rng(4).normal(0, 1.0, m.query.shape)
    loc = Localizer(tmp_path, matcher=m, retrieval=None, mode="portable")
    pose = loc(np.zeros((H, W, 3), np.uint8), threshold=2.0)
    np.testing.assert_array_equal(pose.K, K)
    _check(pose, *QUERY, deg=0.3, atol=0.03)
    monkeypatch.setattr(localize_module, "_MODEL_FOCAL_MARGIN", 0.0)
    camera = loc.model.cameras[1].resized((H, W))
    k, _ = localize_module._focal_search(pose.points2d, pose.points3d, K, camera, 2.0, "portable")
    assert k[0, 0] != K[0, 0]  # the plain minimum moves


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_unturn_maps_turned_pixels_back(turns: int) -> None:
    h, w = 5, 7
    image = np.arange(h * w).reshape(h, w)
    turned = np.rot90(image, turns)
    yx = np.argwhere(np.ones_like(turned, bool))
    back = _unturn(yx[:, ::-1].astype(float), turns, (h, w)).astype(int)
    np.testing.assert_array_equal(image[back[:, 1], back[:, 0]], turned[yx[:, 0], yx[:, 1]])


class _Retrieval:
    """Descriptor [1, 0] for an image with a dark top-left pixel (the references, the upright query), else [0, 1]."""

    def __call__(self, image):
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None] / 255 if isinstance(image, np.ndarray) else image
        x = x if x.dim() == 4 else x[None]
        dark = (x[:, 0, 0, 0] < 0.5).float()
        d = torch.stack([dark, 1 - dark], 1)
        return SimpleNamespace(descriptor=d if torch.is_tensor(image) and image.dim() == 4 else d[0])


class _UprightMatcher(_Matcher):
    """`_Matcher` for an upright view (dark top-left marker), random ones when turned (not rotation invariant)."""

    def match_pairs(self, images, pairs):
        upright = bool(images[0][0, 0, 0] < 0.5)
        for result in super().match_pairs(images, pairs):
            pq, pr = result.matches()
            if not upright:
                pq = torch.from_numpy(np.random.default_rng(3).uniform(0, [W, H], pq.shape)).float()
            yield SimpleNamespace(matches=lambda pq=pq, pr=pr: (pq, pr))


def test_localizer_turned_query(tmp_path: Path) -> None:
    """A photo turned by 90 degrees: retrieval finds the turn back, the matcher sees it upright, the pose and the
    points are in the pixels of the photo as given."""
    _write(tmp_path, binary=True)
    up = np.full((H, W, 3), 255, np.uint8)
    up[:8, :8] = 0  # the marker of the upright view
    loc = Localizer(tmp_path, matcher=_UprightMatcher(K), retrieval=_Retrieval(), mode="portable")
    pose = loc(up, K=K, threshold=2.0)
    _check(pose, *QUERY)
    rz = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])  # camera of np.rot90: x' = y, y' = -x
    k_rot = np.array([[F, 0, (H - 1) / 2], [0, F, (W - 1) / 2], [0, 0, 1]])
    pose = loc(np.rot90(up), K=k_rot, threshold=2.0)
    _check(pose, rz @ QUERY[0], rz @ QUERY[1])
    inl = pose.inliers  # the 2D points are pixels of the turned photo
    proj = pose.points3d[inl] @ pose.R.T + pose.t
    np.testing.assert_allclose(proj[:, :2] / proj[:, 2:] * F + k_rot[:2, 2], pose.points2d[inl], atol=2.0)


def test_importing_matching_leaves_stereo_and_pillow_unimported():
    script = (
        "import sys, fastforks\n"
        "from fastforks.matching import ColmapModel, read_colmap_model\n"
        "loaded = [m for m in ('fastforks.stereo', 'PIL') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "assert fastforks.stereo.geometry.cameras  # still reachable as attributes afterwards\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
