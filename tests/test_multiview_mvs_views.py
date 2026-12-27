"""`multiview.mvs_views`: sources, depth range and undistorted photos from a COLMAP model of known geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from fastforks import multiview
from fastforks._core.errors import InputError

if TYPE_CHECKING:
    from pathlib import Path

W, H, F = 200, 150, 180.0
POINTS = np.random.default_rng(0).uniform([-1, -0.8, 9], [1, 0.8, 11], (300, 3))
X = {"a.png": 0.0, "b.png": 0.05, "c.png": 0.9, "d.png": 4.0, "e.png": 50.0}  # camera centres on the x axis


def _look(name: str, xy: np.ndarray) -> np.ndarray:
    """The plane z = 10 with a smooth pattern, seen by camera `name` at normalised image points `xy` (undistorted)."""
    p = xy * 10 + [X[name], 0]
    return np.stack([127 + 100 * np.sin(2 * p[..., 0]), 127 + 100 * np.cos(3 * p[..., 1]), 90 + 30 * p[..., 0]], -1)


def _scene(folder: Path, *, k1: float = 0.0, tracks: bool = True, tall: str = "") -> None:
    """Cameras in a row that look along z; every one but `e.png` observes the points that project into it."""
    sparse = folder / "sparse" / "0"
    sparse.mkdir(parents=True)
    (folder / "images").mkdir()
    cams, images = [], []
    for i, (name, x) in enumerate(X.items(), 1):
        w, h = (H, W) if name == tall else (W, H)
        cams.append(f"{i} SIMPLE_RADIAL {w} {h} {F} {w / 2} {h / 2} {k1}")
        xy = (POINTS[:, :2] - [x, 0]) / POINTS[:, 2:]
        uv = xy * (1 + k1 * (xy**2).sum(-1, keepdims=True)) * F + [w / 2, h / 2]
        seen = ((uv >= 0) & (uv <= [w, h])).all(-1) & tracks
        obs = " ".join(f"{u} {v} {j + 1}" for j, (u, v) in enumerate(uv.tolist()) if seen[j])
        images += [f"{i} 1 0 0 0 {-x} 0 0 {i} {name}", obs]
        gy, gx = np.mgrid[:h, :w]
        d = np.stack([(gx + 0.5 - w / 2) / F, (gy + 0.5 - h / 2) / F], -1)
        u = d
        for _ in range(30):  # distorted -> undistorted
            u = d / (1 + k1 * (u**2).sum(-1, keepdims=True))
        Image.fromarray(np.rint(_look(name, u)).clip(0, 255).astype(np.uint8)).save(folder / "images" / name)
    (sparse / "cameras.txt").write_text("\n".join(cams) + "\n")
    (sparse / "images.txt").write_text("\n".join(images) + "\n")
    points = [f"{j + 1} {x} {y} {z} 1 2 3 0.5" for j, (x, y, z) in enumerate(POINTS.tolist())]
    (sparse / "points3D.txt").write_text("\n".join(points) + "\n")


def test_sources_and_range(tmp_path: Path) -> None:
    _scene(tmp_path)
    views = multiview.mvs_views(tmp_path)
    assert [v.names[0] for v in views] == ["a.png", "b.png", "c.png", "d.png"]  # e.png sees nothing the others see
    a = views[0]
    assert a.names[1] == "c.png"  # 5 degrees; b.png is too close to give depth
    assert set(a.names[2:]) == {"b.png", "d.png"}
    assert a.shared[0] <= 300
    z = np.quantile(POINTS[:, 2], [0.01, 0.99])
    np.testing.assert_allclose(a.depth_range, z * [0.75, 1.25], rtol=1e-3)
    np.testing.assert_allclose(a.cam_to_world[1][:3, 3], [0.9, 0, 0])
    np.testing.assert_allclose(a.intrinsics[0], [[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
    assert a.mask.all()
    assert set(a.cameras) == {"intrinsics", "cam_to_world", "depth_range"}
    one = multiview.mvs_views(tmp_path, tmp_path / "images", sources=1)[0]
    assert one.names == ("a.png", "c.png")


@pytest.mark.parametrize("k1", [-0.3, 0.3])
def test_undistorted_photos(tmp_path: Path, k1: float) -> None:
    _scene(tmp_path, k1=k1)
    v = multiview.mvs_views(tmp_path)[0]
    gy, gx = np.mgrid[:H, :W]
    k = v.intrinsics[0]
    want = _look("a.png", np.stack([(gx - k[0, 2]) / k[0, 0], (gy - k[1, 2]) / k[1, 1]], -1)).clip(0, 255)
    assert np.abs(v.images[0].astype(float) - want)[v.mask].mean() < 1
    assert v.mask.all() == (k1 < 0)  # the other sign leaves a black border
    assert v.mask.mean() > 0.8
    assert not v.images[0][~v.mask].any()


def test_scaled_and_mixed_sizes(tmp_path: Path) -> None:
    _scene(tmp_path, tall="c.png")
    v = multiview.mvs_views(tmp_path, long_side=100)
    a, c = v[0], v[2]
    assert {im.shape for im in a.images} == {(100, 100, 3)}  # 100 x 75 and 75 x 100 photos on one canvas
    assert a.mask[:75].all()
    assert not a.mask[75:].any()
    assert c.mask[:, :75].all()
    assert not c.mask[:, 75:].any()
    np.testing.assert_allclose(a.intrinsics[0][:2, 2], [49.5, 37.0])
    np.testing.assert_allclose(a.intrinsics[0][0, 0], F / 2)


def test_errors(tmp_path: Path) -> None:
    _scene(tmp_path, tracks=False)
    with pytest.raises(InputError, match="observe the same 3D points"):
        multiview.mvs_views(tmp_path)
    with pytest.raises(InputError, match="sources must be"):
        multiview.mvs_views(tmp_path, sources=0)
    with pytest.raises(InputError, match="long_side must be"):
        multiview.mvs_views(tmp_path, long_side=8)
