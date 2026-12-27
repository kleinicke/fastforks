"""MVSAnywhere's depth range from the camera distances."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.multiview._api import _check_baselines
from fastforks.multiview.models.mvsanywhere.model import geometry, planes


def _cameras(*x: float) -> torch.Tensor:
    c2w = torch.eye(4).repeat(len(x), 1, 1)
    c2w[:, 0, 3] = torch.tensor(x)
    return c2w


def test_a_view_from_the_same_place_does_not_change_the_range() -> None:
    k = torch.tensor([[50.0, 0, 32], [0, 50, 24], [0, 0, 1]])
    want = geometry(k.repeat(3, 1, 1), _cameras(0, 0.1, 0.33), 12, 16).rng
    for same in (0.0, 1e-9, 1e-3):
        g = geometry(k.repeat(4, 1, 1), _cameras(0, 0.1, same, 0.33), 12, 16)
        assert torch.equal(g.rng, want)
        assert planes(g.rng).isfinite().all()


def test_cameras_in_one_place_are_refused() -> None:
    with pytest.raises(InputError, match="same place"):
        _check_baselines(_cameras(5e6, 5e6).numpy())
    _check_baselines(_cameras(0, 0.01).numpy())
    far = np.tile(np.eye(4), (2, 1, 1))
    far[:, 0, 3] = 5e6, 5e6 + 0.3
    _check_baselines(far)
