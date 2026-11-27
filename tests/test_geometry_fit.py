"""`stereo.geometry` fits: Umeyama Sim(3), robust scale/shift, plane RANSAC, PCA boxes, DLT triangulation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.stereo import geometry as g


def rotation(gen: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.linalg.det(q) > 0 else -q


def numpy_umeyama(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Reference: Umeyama 1991, eqs. 34-42."""
    ma, mb = a.mean(0), b.mean(0)
    cov = (b - mb).T @ (a - ma) / len(a)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    c = np.trace(np.diag(d) @ s) / ((a - ma) ** 2).sum(1).mean()
    return c, r, mb - c * r @ ma


# --- Sim(3) -----------------------------------------------------------------------------------------------------------


def test_umeyama_recovers_a_similarity_and_matches_numpy() -> None:
    gen = torch.Generator().manual_seed(0)
    r = rotation(gen)
    a = torch.randn(50, 3, generator=gen, dtype=torch.float64)
    b = 2.5 * a @ r.T + torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    b_noisy = b + torch.randn(50, 3, generator=gen, dtype=torch.float64) * 0.01
    sim = g.umeyama(a, b_noisy)
    s_ref, r_ref, t_ref = numpy_umeyama(a.numpy(), b_noisy.numpy())
    assert float(sim.scale) == pytest.approx(s_ref, rel=1e-5)
    np.testing.assert_allclose(sim.R.numpy(), r_ref, atol=1e-5)
    np.testing.assert_allclose(sim.t.numpy(), t_ref, atol=1e-5)
    assert float(sim.scale) == pytest.approx(2.5, rel=1e-2)
    assert float(sim.rmse) < 0.03
    torch.testing.assert_close(sim.apply(a.float()), b.float(), atol=0.05, rtol=0)
    assert sim.matrix.shape == (4, 4)


def test_umeyama_batch_rigid_and_weights() -> None:
    gen = torch.Generator().manual_seed(1)
    rs = torch.stack([rotation(gen) for _ in range(4)])
    a = torch.randn(4, 30, 3, generator=gen, dtype=torch.float64)
    b = a @ rs.transpose(1, 2) + 1.0
    b[:, :5] += 10  # outliers, weighted out
    w = torch.ones(4, 30)
    w[:, :5] = 0
    sim = g.umeyama(a, b, scale=False, weights=w)
    assert sim.R.shape == (4, 3, 3)
    torch.testing.assert_close(sim.scale, torch.ones(4))
    torch.testing.assert_close(sim.R, rs.float(), atol=1e-5, rtol=0)
    torch.testing.assert_close(sim.t, torch.ones(4, 3), atol=1e-5, rtol=0)


def test_umeyama_reflection_is_not_returned() -> None:
    gen = torch.Generator().manual_seed(2)
    a = torch.randn(20, 3, generator=gen)
    sim = g.umeyama(a, a * torch.tensor([1.0, 1.0, -1.0]))  # a mirror: the best rotation, det +1
    assert float(torch.linalg.det(sim.R)) == pytest.approx(1.0, abs=1e-5)


def test_umeyama_errors() -> None:
    with pytest.raises(InputError, match="N >= 3"):
        g.umeyama(torch.zeros(2, 3), torch.zeros(2, 3))
    with pytest.raises(InputError, match="weights"):
        g.umeyama(torch.randn(5, 3), torch.randn(5, 3), weights=torch.zeros(5))


# --- Scale and shift --------------------------------------------------------------------------------------------------


def test_scale_shift_least_squares_equals_polyfit() -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(40, 30, generator=gen) * 5
    y = 1.7 * x + 0.3 + torch.randn(40, 30, generator=gen) * 0.05
    fit = g.fit_scale_shift(x, y, iterations=0)
    a, b = np.polyfit(x.flatten().double().numpy(), y.flatten().double().numpy(), 1)
    assert float(fit.scale) == pytest.approx(a, rel=1e-5)
    assert float(fit.shift) == pytest.approx(b, abs=1e-5)
    assert fit.inliers.shape == (40, 30)


def test_scale_shift_is_robust_to_outliers_and_respects_mask() -> None:
    gen = torch.Generator().manual_seed(1)
    x = torch.rand(2000, generator=gen) * 5 + 1
    y = 2.0 * x - 0.5 + torch.randn(2000, generator=gen) * 0.02
    bad = torch.rand(2000, generator=gen) < 0.25
    y[bad] = torch.rand(int(bad.sum()), generator=gen) * 50
    y[:10] = float("nan")  # ignored
    fit = g.fit_scale_shift(x, y)
    assert float(fit.scale) == pytest.approx(2.0, rel=5e-3)
    assert float(fit.shift) == pytest.approx(-0.5, abs=0.02)
    assert not fit.inliers[:10].any()
    assert float((fit.inliers & bad).float().mean()) < 0.01
    plain = g.fit_scale_shift(x, y, iterations=0)
    assert abs(float(plain.scale) - 2.0) > 0.1  # least squares alone is pulled away
    scale_only = g.fit_scale_shift(x, 3 * x, shift=False, mask=~bad)
    assert float(scale_only.scale) == pytest.approx(3.0, rel=1e-5)
    assert float(scale_only.shift) == 0
    torch.testing.assert_close(scale_only.apply(x), 3 * x)


def test_scale_shift_errors() -> None:
    with pytest.raises(InputError, match="one shape"):
        g.fit_scale_shift(torch.zeros(3), torch.zeros(4))
    with pytest.raises(InputError, match="equal"):
        g.fit_scale_shift(torch.ones(5), torch.arange(5.0))
    with pytest.raises(InputError, match="mask must be bool"):
        g.fit_scale_shift(torch.zeros(3), torch.zeros(3), mask=torch.ones(3))


# --- Planes and boxes -------------------------------------------------------------------------------------------------


def plane_scene(n: int = 3000, outliers: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """A tilted floor 1.5 below a camera (y down) plus clutter: points, normal, offset, inlier mask."""
    gen = torch.Generator().manual_seed(3)
    normal = torch.tensor([0.0, -1.0, 0.2])
    normal = normal / normal.norm()
    u = torch.linalg.cross(normal, torch.tensor([1.0, 0, 0]))
    u = u / u.norm()
    v = torch.linalg.cross(normal, u)
    st = torch.rand(n, 2, generator=gen) * 6 - 3
    pts = -1.5 * normal + st[:, :1] * u + st[:, 1:] * v + torch.tensor([0.0, 0.0, 4.0]) * 0
    pts = pts + normal * torch.randn(n, 1, generator=gen) * 0.003
    good = torch.rand(n, generator=gen) >= outliers
    pts[~good] = torch.rand(int((~good).sum()), 3, generator=gen) * 4 - 2
    return pts, normal, 1.5, good


def test_plane_ransac_finds_the_floor() -> None:
    pts, normal, offset, good = plane_scene()
    plane = g.fit_plane(pts, threshold=0.01)
    angle = math.degrees(math.acos(min(1.0, abs(float(plane.normal @ normal)))))
    assert angle < 0.5
    assert float(plane.offset) == pytest.approx(offset, abs=0.005)
    assert float(plane.offset) > 0  # oriented towards the origin
    assert float(plane.distance(torch.zeros(3))) == pytest.approx(float(plane.offset))
    assert float((plane.inliers & good).sum() / good.sum()) > 0.98
    assert float(plane.rmse) < 0.005
    torch.testing.assert_close(plane.distance(plane.project(pts)), torch.zeros(len(pts)), atol=1e-5, rtol=0)


def test_plane_on_a_point_map_with_nan_and_mask() -> None:
    pts, normal, _, good = plane_scene(n=60 * 50)
    pmap = pts.reshape(60, 50, 3).clone()
    pmap[0] = float("nan")
    mask = good.reshape(60, 50)
    plane = g.fit_plane(pmap, threshold=0.01, mask=mask)
    assert plane.inliers.shape == (60, 50)
    assert not plane.inliers[0].any()
    assert not (plane.inliers & ~mask).any()
    assert abs(float(plane.normal @ normal)) > 0.9999


def test_plane_errors() -> None:
    with pytest.raises(InputError, match="threshold"):
        g.fit_plane(torch.randn(10, 3), threshold=0)
    with pytest.raises(InputError, match="at least 3"):
        g.fit_plane(torch.randn(2, 3), threshold=0.1)
    with pytest.raises(InputError, match="collinear"):
        g.fit_plane(torch.arange(30.0).reshape(10, 3) * torch.ones(1, 3), threshold=0.1)
    with pytest.raises(InputError, match=r"\[\.\.\., 3\]"):
        g.fit_plane(torch.randn(10, 2), threshold=0.1)


def test_oriented_box_of_a_rotated_box() -> None:
    gen = torch.Generator().manual_seed(4)
    r = rotation(gen).float()
    size = torch.tensor([4.0, 2.0, 1.0])
    local = (torch.rand(20000, 3, generator=gen) - 0.5) * size
    pts = local @ r.T + torch.tensor([1.0, 2.0, 3.0])
    box = g.oriented_box(pts)
    torch.testing.assert_close(box.size, size, atol=0.05, rtol=0)
    torch.testing.assert_close(box.center, torch.tensor([1.0, 2.0, 3.0]), atol=0.05, rtol=0)
    torch.testing.assert_close((box.axes @ r).abs(), torch.eye(3), atol=0.02, rtol=0)
    assert float(torch.linalg.det(box.axes)) == pytest.approx(1.0, abs=1e-5)
    assert float(box.volume) == pytest.approx(8.0, rel=0.03)
    local_box = (pts - box.center) @ box.axes.T
    assert bool((local_box.abs() <= box.size / 2 + 1e-4).all())  # tight and enclosing
    assert box.corners().shape == (8, 3)


def test_oriented_box_standing_on_a_plane() -> None:
    gen = torch.Generator().manual_seed(5)
    pts = (torch.rand(5000, 3, generator=gen) - 0.5) * torch.tensor([3.0, 0.5, 1.0])
    up = torch.tensor([0.0, 1.0, 0.0])  # the short axis is "up": kept as an axis though it is not the longest
    box = g.oriented_box(pts, up=up)
    torch.testing.assert_close(box.axes[2], up, atol=1e-6, rtol=0)
    assert float(box.size[2]) == pytest.approx(0.5, abs=0.01)
    assert float(box.size[0]) == pytest.approx(3.0, abs=0.02)
    with pytest.raises(InputError, match="no finite point"):
        g.oriented_box(torch.full((4, 3), float("nan")))


# --- Triangulation ----------------------------------------------------------------------------------------------------


def cameras(v: int, gen: torch.Generator) -> torch.Tensor:
    k = torch.tensor([[800.0, 0, 640], [0, 800, 360], [0, 0, 1]], dtype=torch.float64)
    out = []
    for i in range(v):
        r = torch.linalg.matrix_exp(torch.tensor([[0, 0, 0.1 * i], [0, 0, 0], [-0.1 * i, 0, 0]], dtype=torch.float64))
        t = (
            torch.tensor([-0.3 * i, 0.05 * i, 0.0], dtype=torch.float64)
            + torch.randn(3, generator=gen, dtype=torch.float64) * 0.01
        )
        out.append(k @ torch.cat((r, t[:, None]), 1))
    return torch.stack(out)


def project(pm: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    h = torch.einsum("vij,nj->vni", pm, torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), 1))
    return h[..., :2] / h[..., 2:]


def test_triangulate_is_exact_without_noise_and_matches_numpy() -> None:
    gen = torch.Generator().manual_seed(6)
    pm = cameras(3, gen)
    x = torch.randn(100, 3, generator=gen, dtype=torch.float64) + torch.tensor([0.0, 0.0, 5.0], dtype=torch.float64)
    px = project(pm, x)
    torch.testing.assert_close(g.triangulate(px, pm), x.float(), atol=1e-4, rtol=0)
    noisy = px + torch.randn(px.shape, generator=gen, dtype=torch.float64) * 0.5
    got = g.triangulate(noisy.numpy(), pm.numpy())
    ref = []
    for n in range(100):  # numpy reference: SVD of the stacked DLT rows of Hartley-normalised views
        rows = []
        for v in range(3):
            q, p = noisy[v].numpy(), pm[v].numpy()
            c = q.mean(0)
            s = 1 / np.linalg.norm(q - c, axis=1).mean()
            t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
            u, w = (q[n] - c) * s
            tp = t @ p
            rows += [u * tp[2] - tp[0], w * tp[2] - tp[1]]
        h = np.linalg.svd(np.array(rows))[2][-1]
        ref.append(h[:3] / h[3])
    np.testing.assert_allclose(got.numpy(), np.array(ref), atol=1e-4)
    assert float((got.double() - x).norm(dim=1).median()) < 0.05


def test_triangulate_mask_and_unseen_tracks() -> None:
    gen = torch.Generator().manual_seed(7)
    pm = cameras(3, gen)
    x = torch.randn(10, 3, generator=gen, dtype=torch.float64) + torch.tensor([0.0, 0.0, 5.0], dtype=torch.float64)
    px = project(pm, x)
    px[2, :5] = 1e4  # wrong in view 2, masked out
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[2, :5] = False
    mask[1:, 9] = False  # track 9: one view only
    out = g.triangulate(px, pm, mask=mask)
    torch.testing.assert_close(out[:9], x[:9].float(), atol=1e-4, rtol=0)
    assert bool(out[9].isnan().all())
    with pytest.raises(InputError, match="V >= 2"):
        g.triangulate(px[:1], pm[:1])
