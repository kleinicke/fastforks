"""gem-x-body's SOMA fit kernels (`soma_fit`) against the torch fit in `pose.models.gemx.cuda`."""

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import soma_fit
from fastforks.pose.models.gemx import cuda as gcuda


def _skip_unbuilt() -> None:
    try:
        soma_fit.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("soma_fit binary not built")


def _rotations(rows: int, gen: torch.Generator) -> torch.Tensor:
    """Turns of up to 1 rad: the one- and two-point fits stay well-posed (a rank-1 covariance of a half turn is not)."""
    axis = torch.randn(rows, 3, dtype=torch.float64, device="cuda", generator=gen)
    axis = axis / axis.norm(dim=1, keepdim=True)
    angle = torch.rand(rows, dtype=torch.float64, device="cuda", generator=gen)[:, None, None]
    k = torch.zeros(rows, 3, 3, dtype=torch.float64, device="cuda")
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(1, 2)
    return torch.eye(3, dtype=torch.float64, device="cuda") + angle.sin() * k + (1 - angle.cos()) * k @ k


@pytest.mark.gpu
def test_first_matches_torch_fit() -> None:
    """Gather + covariance + rotation: ragged vertex lists (1, 2, many), flat and collinear sets, noisy rotations."""
    _skip_unbuilt()
    gen = torch.Generator(device="cuda").manual_seed(5)
    batch, joints, width, verts = 3, 7, 300, 2500
    count = torch.tensor([300, 1, 2, 37, 150, 3, 299], device="cuda")
    near = torch.randperm(verts, device="cuda", generator=gen)[: joints * width].reshape(joints, width)  # disjoint
    mask = torch.arange(width, device="cuda")[None] < count[:, None]
    near = near * mask
    origin = torch.randn(joints, width, 3, dtype=torch.float64, device="cuda", generator=gen)
    origin[3, :, 2] = 0  # flat: the regulariser and the plane term
    origin[5] = origin[5, :1] * torch.arange(width, device="cuda")[:, None]  # collinear
    origin = origin * mask[..., None]
    turn = _rotations(batch * joints, gen).reshape(batch, joints, 3, 3).float()
    centre = torch.randn(batch, joints, 3, device="cuda", generator=gen)
    mesh = torch.randn(batch, verts, 3, device="cuda", generator=gen)
    # each joint's near vertices at its turned origin + noise: a well-posed fit with a known answer
    moved = torch.einsum("bmij,mnj->bmni", turn, origin.float()) + centre[:, :, None]
    mesh[:, near[mask]] = (moved + 1e-3 * torch.randn(moved.shape, device="cuda", generator=gen))[:, mask]
    got = soma_fit.first(mesh, centre, near, origin, count)
    assert got is not None
    target = (mesh[:, near] - centre[:, :, None]).double() * mask[None, :, :, None]
    want = gcuda._best_rotation(
        target.reshape(batch * joints, -1, 3),
        origin.expand(batch, -1, -1, -1).reshape(batch * joints, -1, 3),
        count.expand(batch, -1).reshape(-1),
    ).reshape(batch, joints, 3, 3)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
    eye = torch.eye(3, dtype=torch.float64, device="cuda")
    torch.testing.assert_close(got @ got.transpose(-1, -2), eye.expand_as(got), rtol=0, atol=1e-12)
    torch.testing.assert_close(torch.linalg.det(got), torch.ones(batch, joints, dtype=torch.float64, device="cuda"))


@pytest.mark.gpu
def test_rotation_matches_torch_fit() -> None:
    """Small padded pairs (the child joints): per-row counts, the count repeating every P rows."""
    _skip_unbuilt()
    gen = torch.Generator(device="cuda").manual_seed(6)
    period, batch, width = 5, 4, 3
    count = torch.tensor([3, 2, 1, 2, 3], device="cuda")
    mask = (torch.arange(width, device="cuda")[None] < count[:, None]).repeat(batch, 1)
    start = torch.randn(period * batch, width, 3, dtype=torch.float64, device="cuda", generator=gen) * mask[..., None]
    goal = (_rotations(period * batch, gen) @ start.transpose(1, 2)).transpose(1, 2)
    goal = goal + 1e-2 * torch.randn(goal.shape, dtype=torch.float64, device="cuda", generator=gen) * mask[..., None]
    got = soma_fit.rotation(goal, start, count)
    assert got is not None
    want = gcuda._best_rotation(goal, start, count.repeat(batch))
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
