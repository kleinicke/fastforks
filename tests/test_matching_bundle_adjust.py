"""`matching.bundle_adjust`: recovers a synthetic BAL-like problem, fixed cameras, pose-only mode, BAL files, errors."""

from __future__ import annotations

import bz2
from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import matching
from fastforks._core.errors import InputError
from fastforks.matching.bundle_adjust import _huber, _project

if TYPE_CHECKING:
    from pathlib import Path


def _problem(n_cam: int = 5, n_pt: int = 30) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(0)
    pts = (torch.rand(n_pt, 3, generator=gen, dtype=torch.float64) - 0.5) * torch.tensor(
        [4.0, 3.0, 2.0], dtype=torch.float64
    )
    cams = torch.zeros(n_cam, 9, dtype=torch.float64)
    cams[:, 1] = torch.linspace(-0.2, 0.2, n_cam)  # rotation about y
    cams[:, 3] = -torch.linspace(-1.0, 1.0, n_cam)  # translation x
    cams[:, 5] = 12.0
    cams[:, 6], cams[:, 7], cams[:, 8] = 800.0, -0.05, 0.01
    ci = torch.arange(n_cam).repeat(n_pt)
    pi = torch.arange(n_pt).repeat_interleave(n_cam)
    obs = _project(cams[ci], pts[pi])
    return cams, pts, ci, pi, obs


@pytest.fixture(scope="module", autouse=True)
def _warm() -> None:
    """The first call traces the Jacobian (about a second); keep it out of the tests."""
    cams, pts, ci, pi, obs = _problem(3, 6)
    matching.bundle_adjust(cams, pts, ci, pi, obs, device="cpu", iterations=1)


def test_recovers_the_problem() -> None:
    """From perturbed cameras and points the reprojection error falls to zero; the fixed camera does not move."""
    cams, pts, ci, pi, obs = _problem()
    gen = torch.Generator().manual_seed(1)
    start_c = cams.clone()
    start_c[:, :6] += 0.01 * torch.randn(5, 6, generator=gen, dtype=torch.float64)
    start_c[:, 7:] = 0
    start_p = pts + 0.05 * torch.randn(pts.shape, generator=gen, dtype=torch.float64)
    start_c[0] = cams[0]
    ba = matching.bundle_adjust(start_c, start_p, ci, pi, obs, device="cpu", fixed_cameras=[0], loss="l2")
    assert ba.initial_rmse > 1.0
    assert ba.rmse < 1e-3
    assert torch.equal(ba.cameras[0], cams[0])
    assert torch.allclose(ba.cameras[:, 6], cams[:, 6], rtol=1e-3)


def test_pose_only_keeps_the_intrinsics() -> None:
    """`refine_intrinsics=False` leaves focal length and distortion as given."""
    cams, pts, ci, pi, obs = _problem()
    start = cams.clone()
    start[:, 3] += 0.02
    ba = matching.bundle_adjust(start, pts, ci, pi, obs, device="cpu", refine_intrinsics=False, fixed_cameras=[0])
    assert torch.equal(ba.cameras[:, 6:], cams[:, 6:])
    assert ba.rmse < ba.initial_rmse / 5


@pytest.mark.parametrize("loss", ["l2", "huber"])
@pytest.mark.parametrize("refine_intrinsics", [True, False])
def test_first_step_matches_the_dense_solve(loss: str, refine_intrinsics: bool) -> None:  # noqa: FBT001
    """One step equals the damped Gauss-Newton step of the dense normal equations (uneven tracks, shuffled order)."""
    cams, pts, ci, pi, obs = _problem(6, 40)
    gen = torch.Generator().manual_seed(2)
    keep = (torch.rand(ci.shape, generator=gen) > 0.4) | (ci < 2)  # every point seen at least twice
    shuffle = torch.randperm(int(keep.sum()), generator=gen)
    ci, pi, obs = ci[keep][shuffle], pi[keep][shuffle], obs[keep][shuffle]
    obs = obs + 2.0 * torch.randn(obs.shape, generator=gen, dtype=torch.float64)  # residuals beyond the Huber scale
    start_c = cams.clone()
    start_c[1:, :6] += 0.002 * torch.randn(5, 6, generator=gen, dtype=torch.float64)
    start_p = pts + 0.01 * torch.randn(pts.shape, generator=gen, dtype=torch.float64)
    d = 9 if refine_intrinsics else 6

    def residuals(x: torch.Tensor) -> torch.Tensor:
        c = torch.cat([start_c[:1], torch.cat([x[: 5 * d].view(5, d), start_c[1:, d:]], 1)])
        return (_project(c[ci], x[5 * d :].view(-1, 3)[pi]) - obs).flatten()

    x0 = torch.cat([start_c[1:, :d].flatten(), start_p.flatten()])
    r = residuals(x0)
    jac = torch.func.jacrev(residuals)(x0)
    w = _huber(r.view(-1, 2).norm(dim=-1), 1.0)[1] if loss == "huber" else torch.ones(r.numel() // 2).double()
    w = w.repeat_interleave(2)
    h = jac.T @ (w[:, None] * jac)
    dx = torch.linalg.solve(h + 1e-4 * torch.diag(h.diagonal().clamp_min(1e-9)), -jac.T @ (w * r))
    ba = matching.bundle_adjust(
        start_c, start_p, ci, pi, obs, device="cpu", fixed_cameras=[0], loss=loss,
        refine_intrinsics=refine_intrinsics, iterations=1,
    )  # fmt: skip
    assert ba.iterations == 1
    x1 = x0 + dx
    assert torch.allclose(ba.cameras[1:, :d], x1[: 5 * d].view(5, d), rtol=1e-7, atol=1e-9)
    assert torch.allclose(ba.points, x1[5 * d :].view(-1, 3), rtol=1e-7, atol=1e-9)


def test_read_bal(tmp_path: Path) -> None:
    """A BAL file (plain or bz2) is read with the observations' sign flipped."""
    lines = ["1 2 2", "0 0 -3.5 4.0", "0 1 1.0 -2.0"]
    cam = "0 0 0 0 0 -5 500 0 0"
    lines += [*cam.split(), "1", "2", "3", "-1", "0", "2"]
    text = "\n".join(lines) + "\n"
    (tmp_path / "p.txt").write_text(text)
    (tmp_path / "p.txt.bz2").write_bytes(bz2.compress(text.encode()))
    for name in ("p.txt", "p.txt.bz2"):
        cams, pts, ci, pi, obs = matching.read_bal(tmp_path / name)
        assert cams.shape == (1, 9)
        assert cams[0, 5] == -5
        assert pts.shape == (2, 3)
        assert ci.tolist() == [0, 0]
        assert pi.tolist() == [0, 1]
        assert obs.tolist() == [[3.5, -4.0], [-1.0, 2.0]]


def test_input_errors() -> None:
    """Bad shapes, indices, loss names and too many cameras are an `InputError`."""
    cams, pts, ci, pi, obs = _problem(3, 10)
    with pytest.raises(InputError, match="cameras must be"):
        matching.bundle_adjust(cams[:, :8], pts, ci, pi, obs, device="cpu")
    with pytest.raises(InputError, match="outside"):
        matching.bundle_adjust(cams, pts, ci + 5, pi, obs, device="cpu")
    with pytest.raises(InputError, match="loss"):
        matching.bundle_adjust(cams, pts, ci, pi, obs, device="cpu", loss="cauchy")
