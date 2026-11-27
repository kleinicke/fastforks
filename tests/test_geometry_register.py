"""Point-cloud registration (`geometry.register`, `geometry.icp`) and the PLY reader on small synthetic scenes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.stereo import geometry as g

if TYPE_CHECKING:
    from pathlib import Path


def _scene(n: int, seed: int) -> torch.Tensor:
    """`n` points on an asymmetric scene: floor, two walls, a sphere and a box (metres, ~2 m across)."""
    gen = torch.Generator().manual_seed(seed)
    u = torch.rand(n, 3, generator=gen)
    part = torch.randint(0, 5, (n,), generator=gen)
    floor = torch.stack([2 * u[:, 0], 1.5 * u[:, 1], torch.zeros(n)], 1)
    wall = torch.stack([2 * u[:, 0], torch.zeros(n), u[:, 1]], 1)
    side = torch.stack([torch.zeros(n), 1.5 * u[:, 0], 0.8 * u[:, 1]], 1)
    d = torch.randn(n, 3, generator=gen)
    sphere = 0.25 * d / d.norm(dim=1, keepdim=True) + torch.tensor([1.3, 0.9, 0.25])
    face = torch.randint(0, 3, (n,), generator=gen)
    box = 0.3 * u.clone()
    box[torch.arange(n), face] = 0.0
    box = box * torch.tensor([1.0, 1.6, 2.0]) + torch.tensor([0.3, 0.4, 0.0])
    p = torch.stack([floor, wall, side, sphere, box])[part, torch.arange(n)]
    return p + 0.002 * torch.randn(n, 3, generator=gen)


def _rotation(axis: list[float], degrees: float) -> torch.Tensor:
    k = torch.tensor(axis) / torch.tensor(axis).norm()
    kx = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = math.radians(degrees)
    return torch.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx


def _errors(reg: g.Registration, r: torch.Tensor, t: torch.Tensor) -> tuple[float, float]:
    cos = ((reg.R.T @ r).trace() - 1) / 2
    return math.degrees(math.acos(float(cos.clamp(-1, 1)))), float((reg.t - t).norm())


@pytest.mark.slow
def test_register_recovers_a_large_rotation() -> None:
    """Two scans of one room from different sensors, 120 deg apart, 50 % overlap: global registration finds the pose."""
    src, tgt = _scene(6000, 0), _scene(6000, 1)
    src, tgt = src[src[:, 0] < 1.5], tgt[tgt[:, 0] > 0.5]  # partial overlap
    c1, c2 = torch.tensor([0.8, 1.2, 0.6]), torch.tensor([1.4, 1.0, 0.5])  # the sensors: each cloud's origin
    r = _rotation([0.3, -0.5, 1.0], 120)
    reg = g.register(src - c1, (tgt - c2) @ r.T, voxel=0.04)
    rre, rte = _errors(reg, r, r @ (c1 - c2))
    assert rre < 1.0 and rte < 0.02, (rre, rte)  # noqa: PT018
    assert reg.fitness > 0.3 and reg.matches >= 10  # noqa: PT018


def test_icp_refines_a_rough_pose() -> None:
    """Point-to-plane ICP from a 4 deg / 5 cm error converges to the exact pose; `init` is honoured."""
    src, tgt = _scene(3000, 2), _scene(3000, 3)
    r, t = _rotation([1.0, 0.2, 0.1], 4), torch.tensor([0.05, 0.0, -0.03])
    reg = g.icp(src, tgt @ r.T + t, threshold=0.15, voxel=0.03)
    rre, rte = _errors(reg, r, t)
    assert rre < 0.3 and rte < 0.01, (rre, rte)  # noqa: PT018
    again = g.icp(src, tgt @ r.T + t, threshold=0.1, init=reg.matrix)
    assert _errors(again, r, t)[0] < 0.3
    assert int(reg.matches) == 0


def test_registration_result_and_errors() -> None:
    """`matrix` / `apply` / repr of the result; clear errors for bad inputs."""
    r, t = _rotation([0.0, 0.0, 1.0], 90), torch.tensor([1.0, 2.0, 3.0])
    reg = g.Registration(r, t, torch.tensor(1.0), torch.tensor(0.0), torch.tensor(5))
    torch.testing.assert_close(reg.matrix[:3, :3], r)
    torch.testing.assert_close(reg.apply(torch.tensor([[1.0, 0.0, 0.0]])), torch.tensor([[1.0, 3.0, 3.0]]))
    assert "Registration" in repr(reg)
    pts = _scene(100, 4)
    with pytest.raises(InputError, match="3 finite points"):
        g.register(pts[:2], pts)
    with pytest.raises(InputError, match=r"\[\.\.\., 3\]"):
        g.register(pts[:, :2], pts)
    with pytest.raises(InputError, match="voxel"):
        g.register(pts, pts, voxel=-1.0)
    with pytest.raises(InputError, match="threshold"):
        g.icp(pts, pts, threshold=0.0)
    with pytest.raises(InputError, match="init"):
        g.icp(pts, pts, threshold=0.1, init=torch.eye(3))


def test_read_ply_round_trip(tmp_path: Path) -> None:
    """`write_ply` output, a hand-written ascii mesh and a big-endian file read back; non-PLY files are refused."""
    pts = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [np.nan, 0.0, 0.0]], np.float32)
    rgb = np.array([[255, 0, 0], [0, 128, 255], [1, 2, 3]], np.uint8)
    g.write_ply(tmp_path / "a.ply", pts, rgb)
    xyz, colors = g.read_ply(tmp_path / "a.ply")
    np.testing.assert_array_equal(xyz.numpy(), pts[:2])
    np.testing.assert_array_equal(colors.numpy(), rgb[:2])
    ascii_ply = (
        "ply\nformat ascii 1.0\ncomment made by hand\nelement vertex 3\nproperty double x\nproperty double y\n"
        "property double z\nproperty float nx\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "1 2 3 0\n4 5 6 0\n7 8 9.5 0\n3 0 1 2\n"
    )
    (tmp_path / "b.ply").write_text(ascii_ply)
    xyz, colors = g.read_ply(tmp_path / "b.ply")
    assert xyz.dtype == torch.float64 and colors is None  # noqa: PT018
    assert xyz[2].tolist() == [7.0, 8.0, 9.5]
    header = b"ply\nformat binary_big_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
    data = np.arange(6, dtype=">f4").tobytes()
    (tmp_path / "c.ply").write_bytes(header + b"property float z\nend_header\n" + data)
    assert g.read_ply(tmp_path / "c.ply")[0].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    (tmp_path / "d.ply").write_text("solid stl\n")
    with pytest.raises(InputError, match="not a PLY"):
        g.read_ply(tmp_path / "d.ply")
    (tmp_path / "e.ply").write_text("ply\nformat ascii 1.0\nelement face 0\nend_header\n")
    with pytest.raises(InputError, match="x, y, z"):
        g.read_ply(tmp_path / "e.ply")
