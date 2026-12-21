"""`multiview.fuse`: rendered depth of known shapes comes back as their surface within a voxel; floaters filtered."""

import math

import numpy as np
import pytest
import torch

from fastforks import multiview
from fastforks._core.errors import InputError
from fastforks.multiview import _fuse
from fastforks.multiview._fuse import _consistent

H = W = 96
K = torch.tensor([[100.0, 0, (W - 1) / 2], [0, 100.0, (H - 1) / 2], [0, 0, 1]])


def _look_at(centre):
    """Camera at `centre` looking at the origin, OpenCV axes (x right, y down, z forward)."""
    c = torch.as_tensor(centre, dtype=torch.float32)
    z = -c / c.norm()
    x = torch.linalg.cross(z, torch.tensor([0.0, 0.0, 1.0]) if abs(float(z[2])) < 0.9 else torch.tensor([0.0, 1, 0]))
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    m = torch.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, c
    return m


def _rays(c2w):
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    cam = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], -1)  # z = 1
    return cam @ c2w[:3, :3].T, c2w[:3, 3]


def _sphere_depth(c2w, r=1.0):
    d, o = _rays(c2w)
    b = (d * o).sum(-1)
    a = (d * d).sum(-1)
    disc = b**2 - a * (o @ o - r**2)
    t = (-b - disc.clamp(min=0).sqrt()) / a  # z = 1 rays: t is the z-depth
    return torch.where(disc > 0, t, torch.inf)


def _cube_depth(c2w, half=0.8):
    d, o = _rays(c2w)
    with torch.no_grad():
        t1, t2 = (-half - o) / d, (half - o) / d
        near = torch.minimum(t1, t2).amax(-1)
        far = torch.maximum(t1, t2).amin(-1)
    return torch.where(near < far, near, torch.inf)


def _cameras(n=12, dist=3.0):
    out = []
    for i in range(n):
        az, el = 2 * math.pi * i / n, (0.5 if i % 2 else -0.4)
        out.append(
            _look_at([dist * math.cos(az) * math.cos(el), dist * math.sin(az) * math.cos(el), dist * math.sin(el)])
        )
    return torch.stack(out)


def test_sphere_within_a_voxel():
    c2w = _cameras()
    depth = torch.stack([_sphere_depth(m) for m in c2w])
    rgb = torch.zeros(len(c2w), H, W, 3, dtype=torch.uint8)
    rgb[..., 1] = 180
    mesh = multiview.fuse(depth, K, c2w, images=rgb.numpy(), voxel_size=0.04, bounds=((-1.3,) * 3, (1.3,) * 3))
    r = mesh.vertices.norm(dim=1)
    assert len(mesh.faces) > 1000
    assert float((r - 1).abs().max()) < 0.04
    assert int(mesh.colors[:, 1].float().mean().round()) == 180
    vol = torch.einsum("ij,ij->i", mesh.vertices[mesh.faces[:, 0]], torch.linalg.cross(
        mesh.vertices[mesh.faces[:, 1]], mesh.vertices[mesh.faces[:, 2]])).sum() / 6  # fmt: skip
    assert float(vol) > 0  # outward faces


def test_cube_and_outliers_filtered():
    c2w = _cameras()
    depth = torch.stack([_cube_depth(m) for m in c2w])
    noisy = depth.clone()
    g = torch.Generator().manual_seed(0)
    spots = torch.rand(noisy.shape, generator=g) < 0.02
    noisy[spots & torch.isfinite(noisy)] *= 0.6  # floaters in front of the surface
    mesh = multiview.fuse(noisy, K, c2w, voxel_size=0.04)
    err = (mesh.vertices.abs().amax(1) - 0.8).abs()
    assert float(err.quantile(0.95)) < 0.04  # on the cube's surface within a voxel
    assert float(err.max()) < 0.12  # projective TSDF: convex edges bulge by up to the truncation band
    assert mesh.colors is None
    raw = multiview.fuse(noisy, K, c2w, voxel_size=0.04, min_agree=0)
    assert float((raw.vertices.abs().amax(1) - 0.8).abs().max()) > 0.3  # unfiltered: the floaters make surfaces


def test_views_with_one_centre_check_each_other():
    """Rotation-only views (tripod pan): a view is never its own neighbour, so its errors find no agreement."""
    pan = torch.eye(4)
    a = 0.15
    pan[:3, :3] = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    base = _look_at([3.0, 0, 0])
    c2w = torch.stack([base, base @ pan, base @ pan.T])  # one centre
    depth = torch.stack([_sphere_depth(m) for m in c2w])
    depth[1, 40:56, 40:56] *= 0.8  # wrong in view 1 only
    points = multiview.unproject(depth, K, c2w)
    keep = _consistent(depth, K.expand(3, 3, 3), c2w, points, torch.isfinite(depth), 1, 0.01)
    assert not keep[1, 40:56, 40:56].any()
    assert keep[1, 30:36, 40:56].all()


def test_result_and_errors():
    c2w = _cameras(4)
    depth = torch.stack([_sphere_depth(m) for m in c2w])
    with pytest.raises(InputError, match="min_agree"):
        multiview.fuse(depth[:1], K, c2w[:1])
    one = multiview.fuse(depth[:1], K, c2w[:1], min_agree=0, voxel_size=0.05)
    assert len(one.faces) > 0
    with pytest.raises(InputError, match="intrinsics"):
        multiview.fuse(depth)
    with pytest.raises(InputError, match="cam_to_world"):
        multiview.fuse(depth, K, c2w[:2])
    with pytest.raises(InputError, match="mask"):
        multiview.fuse(depth, K, c2w, mask=np.ones((4, H, W)))
    with pytest.raises(InputError, match="no depth left"):
        multiview.fuse(depth, K, c2w, mask=np.zeros((4, H, W), bool))
    with pytest.raises(InputError, match="2\\*\\*27"):
        multiview.fuse(depth, K, c2w, voxel_size=1e-3)
    with pytest.raises(InputError, match="bounds"):
        multiview.fuse(depth, K, c2w, bounds=((0, 0, 0), (1, -1, 1)))
    result = multiview.MultiViewResult(
        depth, None, None, None, K.expand(4, 3, 3), c2w, {}, (0, 1, 2, 3), "metric", "test@1", None
    )
    assert len(multiview.fuse(result, voxel_size=0.05).faces) > 0
    with pytest.raises(InputError, match="for arrays"):
        multiview.fuse(result, K)


@pytest.mark.parametrize(("min_agree", "bounded", "calls"), [(0, True, 0), (1, True, 1), (0, False, 1), (1, False, 1)])
def test_fusion_reuses_the_unprojected_cloud(monkeypatch, min_agree, bounded, calls):

    poses = _cameras(4)
    depth = torch.stack([_sphere_depth(pose) for pose in poses])
    bounds = ((-1.2, -1.2, -1.2), (1.2, 1.2, 1.2)) if bounded else None
    count = 0

    def counted(*args):
        nonlocal count
        count += 1
        return multiview.unproject(*args)

    monkeypatch.setattr(_fuse, "unproject", counted)
    mesh = multiview.fuse(depth, K, poses, min_agree=min_agree, bounds=bounds, voxel_size=0.1)
    assert len(mesh.vertices) > 0
    assert count == calls


@pytest.mark.parametrize("colour", [False, True])
def test_voxel_blocks_do_not_move_or_reorder_the_surface(monkeypatch, colour):
    poses = _cameras(4)
    depth = torch.stack([_sphere_depth(pose) for pose in poses])
    rgb = torch.rand(4, 3, H, W, generator=torch.Generator().manual_seed(7)) if colour else None
    single = multiview.fuse(depth, K, poses, images=rgb, voxel_size=0.1)
    monkeypatch.setattr(_fuse, "_CPU_CHUNK", 1000)
    blocked = multiview.fuse(depth, K, poses, images=rgb, voxel_size=0.1)
    assert torch.equal(single.vertices, blocked.vertices)
    assert torch.equal(single.faces, blocked.faces)
    if colour:
        assert torch.equal(single.colors, blocked.colors)
    else:
        assert single.colors is blocked.colors is None
