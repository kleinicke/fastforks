"""`matching.visual_odometry`: a stub matcher on a synthetic scene, keyframes, lost frames, input errors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from fastforks import matching
from fastforks._core.errors import InputError

K = torch.tensor([[200.0, 0, 160], [0, 200, 120], [0, 0, 1]])


def _scene(n: int, step: float, *, blind: tuple[int, ...] = ()) -> tuple[SimpleNamespace, list[torch.Tensor]]:
    """Cameras moving along x by `step` metres per frame past a bumpy surface; `blind` frames match nothing."""
    gen = torch.Generator().manual_seed(0)
    xy = (torch.rand(300, 2, generator=gen) - 0.5) * torch.tensor([3.0, 2.0])
    pts = torch.cat([xy, 2.5 + 0.3 * torch.rand(300, 1, generator=gen)], 1)  # world points, camera 0 at the origin

    def project(j: int) -> torch.Tensor:
        c = pts - torch.tensor([step * j, 0.0, 0.0])
        return (c[:, :2] / c[:, 2:]) * K[0, 0] + K[:2, 2]

    def matcher(a: int, b: int) -> SimpleNamespace:
        keep = torch.zeros(300, dtype=torch.bool) if b in blind else torch.ones(300, dtype=torch.bool)
        return SimpleNamespace(matches=lambda: (project(a)[keep], project(b)[keep]))

    model = type("M", (), {"device": torch.device("cpu"), "__call__": staticmethod(matcher)})()
    depths = []
    for j in range(n):
        d = torch.zeros(240, 320)
        c = pts - torch.tensor([step * j, 0.0, 0.0])
        uv = (c[:, :2] / c[:, 2:]) * K[0, 0] + K[:2, 2]
        d[uv[:, 1].round().long().clamp(0, 239), uv[:, 0].round().long().clamp(0, 319)] = c[:, 2]
        depths.append(d)
    return model, depths


def test_chain_recovers_the_motion() -> None:
    """The positions follow the true motion (metric from the depth) and far frames become keyframes."""
    model, depths = _scene(6, 0.05)
    traj = matching.visual_odometry(model, list(range(6)), depths, K, max_motion=(0.12, 1.0))
    assert traj.poses.shape == (6, 4, 4)
    assert torch.allclose(traj.positions[:, 0], torch.arange(6, dtype=torch.float64) * 0.05, atol=2e-3)
    assert not traj.lost.any()
    assert traj.keyframes[0]
    assert int(traj.keyframes.sum()) > 1  # 0.25 m of motion with a 0.12 m limit


def test_lost_frame_repeats_the_motion() -> None:
    """A frame without matches is flagged and carries the last motion on."""
    model, depths = _scene(5, 0.05, blind=(3,))
    traj = matching.visual_odometry(model, list(range(5)), depths, K)
    assert traj.lost[3]
    assert int(traj.lost.sum()) == 1
    assert torch.allclose(traj.positions[3, 0], torch.tensor(0.15, dtype=torch.float64), atol=1e-2)


def test_input_errors() -> None:
    """One frame, or a depth that does not fit, is an `InputError`."""
    model, depths = _scene(3, 0.05)
    with pytest.raises(InputError, match="at least two frames"):
        matching.visual_odometry(model, [0], depths[:1], K)
    with pytest.raises(InputError, match="one depth map per frame"):
        matching.visual_odometry(model, [0, 1, 2], depths[:2], K)
    with pytest.raises(InputError, match=r"\[H, W\]"):
        matching.visual_odometry(model, [0, 1], [depths[0][None], depths[1]], K)
