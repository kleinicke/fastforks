"""The camera errors of tools/eval_cameras.py on cameras with known differences."""

import struct

import numpy as np
import pytest

from eval_cameras import auc, colmap_cameras, pose_errors


def _turn(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _camera(degrees: float, centre: tuple[float, float, float]) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = _turn(degrees), centre
    return m


def test_a_similarity_of_the_world_is_no_error():
    true = np.stack([_camera(0, (0, 0, 0)), _camera(20, (1, 0, 0)), _camera(50, (1, 2, 0.5))])
    pred = true.copy()
    pred[:, :3, :3] = _turn(70) @ true[:, :3, :3]
    pred[:, :3, 3] = 3 * true[:, :3, 3] @ _turn(70).T + 5
    assert pose_errors(pred, true).max() < 1e-4


def test_the_larger_angle_counts():
    true = np.stack([_camera(0, (0, 0, 0)), _camera(0, (1, 0, 0))])
    turned = np.stack([_camera(0, (0, 0, 0)), _camera(4, (1, 0, 0))])
    moved = np.stack([_camera(0, (0, 0, 0)), _camera(4, tuple(_turn(10) @ (1, 0, 0)))])
    np.testing.assert_allclose(pose_errors(turned, true), [4], atol=1e-6)
    np.testing.assert_allclose(pose_errors(moved, true), [10], atol=1e-6)


def test_auc():
    assert auc(np.array([0.0, 2.5, 5.0, 90.0]), 5) == pytest.approx(100 * (1 + 0.5) / 4)


def test_colmap_cameras(tmp_path):
    """World to camera in the file (a half turn about z, two 2-D points to skip), camera to world out."""
    entry = struct.pack("<idddddddi", 1, 0, 0, 0, 1, 1, 2, 3, 1) + b"a.jpg\0" + struct.pack("<Q", 2) + bytes(48)
    (tmp_path / "images.bin").write_bytes(struct.pack("<Q", 2) + entry + entry.replace(b"a.jpg", b"b.jpg"))
    cameras = colmap_cameras(tmp_path / "images.bin")
    assert list(cameras) == ["a.jpg", "b.jpg"]
    np.testing.assert_allclose(cameras["b.jpg"], np.linalg.inv(_camera(180, (1, 2, 3))), atol=1e-9)
