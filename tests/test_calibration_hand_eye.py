"""Hand-eye calibration: exact recovery without noise, noisy robustness, both mounts, input errors."""

from __future__ import annotations

import pytest
import torch

from fastforks import calibration
from fastforks._core.errors import InputError

F64 = torch.float64


def _pose(w: list[float], t: list[float]) -> torch.Tensor:
    wv = torch.tensor(w, dtype=F64)
    z = torch.zeros((), dtype=F64)
    k = torch.stack([z, -wv[2], wv[1], wv[2], z, -wv[0], -wv[1], wv[0], z]).view(3, 3)
    m = torch.eye(4, dtype=F64)
    m[:3, :3], m[:3, 3] = torch.linalg.matrix_exp(k), torch.tensor(t, dtype=F64)
    return m


def _scene(
    mode: str, n: int = 12, seed: int = 0, rot_noise: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = _pose([0.1, -0.2, 0.3], [0.02, 0.01, 0.05])
    y = _pose([0.0, 0.5, 0.1], [0.6, 0.1, 0.0])
    g_list, b_list = [], []
    for _ in range(n):
        w = (torch.randn(3, generator=gen, dtype=F64) * 0.5).tolist()
        t = (torch.randn(3, generator=gen, dtype=F64) * 0.1 + torch.tensor([0.4, 0, 0.3], dtype=F64)).tolist()
        g = _pose(w, t)
        # eye in hand: G X B = Y; eye to hand: G^-1 X B = Y, with the robot pose G the gripper -> base transform.
        b_list.append(torch.linalg.inv(x) @ (torch.linalg.inv(g) if mode == "eye_to_hand" else g).inverse() @ y)
        g_list.append(g)
    g_all, b_all = torch.stack(g_list), torch.stack(b_list)
    if rot_noise:
        g_all = torch.stack(
            [m @ _pose((torch.randn(3, generator=gen, dtype=F64) * rot_noise).tolist(), [0, 0, 0]) for m in g_all]
        )
    return g_all, b_all, x


@pytest.mark.parametrize("mode", ["eye_in_hand", "eye_to_hand"])
def test_exact_recovery(mode: str) -> None:
    """Noise-free poses give X to numerical precision, closed form and refined."""
    g, b, x = _scene(mode)
    for refine in ("none", "pose"):
        res = calibration.hand_eye(g, b, mode=mode, refine=refine)
        assert torch.allclose(res.matrix, x, atol=1e-6), (mode, refine)
        assert int(res.used.sum()) == len(g)
        assert float(res.rmse) < 1e-6, (mode, refine)  # finite (JSON of the ComfyUI node), also for the closed form


def test_noisy_refinement_is_accurate() -> None:
    """With noisy robot rotations both solutions stay within 2 mm of the truth."""
    err = {"none": 0.0, "pose": 0.0}
    for seed in range(6):
        g, b, x = _scene("eye_in_hand", n=20, seed=seed, rot_noise=2e-3)
        for r in err:
            err[r] += float((calibration.hand_eye(g, b, refine=r).matrix[:3, 3] - x[:3, 3]).norm()) / 6
    assert err["pose"] < 2e-3
    assert err["none"] < 2e-3


def test_input_errors() -> None:
    """Too few views, mismatched stacks and a bad mode are rejected."""
    g, b, _ = _scene("eye_in_hand", n=2)
    with pytest.raises(InputError):
        calibration.hand_eye(g, b)
    g, b, _ = _scene("eye_in_hand", n=6)
    with pytest.raises(InputError):
        calibration.hand_eye(g, b[:5])
    with pytest.raises(InputError):
        calibration.hand_eye(g, b, mode="sideways")
