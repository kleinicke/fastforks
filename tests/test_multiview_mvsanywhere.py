"""MVSAnywhere's depth range from the camera distances."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.kernels import mvsanywhere as kernels
from fastforks.multiview._api import _check_baselines
from fastforks.multiview.models.mvsanywhere.model import geometry, planes
from fastforks.multiview.models.mvsanywhere.params import network_size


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


@pytest.mark.gpu
@pytest.mark.skipif(not torch.version.hip, reason="a kernel of AMD GPUs")
@pytest.mark.parametrize(("h", "w", "views"), [(24, 32, 3), (25, 31, 1)])
def test_the_cost_volume_of_amd_gpus_is_the_cuda_kernels(h: int, w: int, views: int) -> None:
    """Points inside, outside and behind the source views, and a number of pixels that fills no block."""
    g = torch.Generator("cuda").manual_seed(h)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=g)

    hw = h * w
    y, x = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    ray = torch.stack([(x - w / 2) / w, (y - h / 2) / w, torch.ones(h, w)]).reshape(3, hw).cuda()
    k = torch.tensor([[w, 0, w / 2, 0], [0, w, h / 2, 0], [0, 0, 1, 0]], device="cuda")
    geo = torch.zeros(views, 16, device="cuda")
    geo[:, :12] = (k + torch.tensor([3.0, 2.0, 0.1], device="cuda")[:, None] * rand(views, 3, 4)).reshape(views, 12)
    geo[-1, 11] = -2.0  # the near planes lie behind this view
    geo[:, 12:15] = 0.3 * rand(views, 3)
    src = rand(views, h, w, 16).half()
    planes_, depth_range = torch.linspace(0.5, 5, 64, device="cuda"), torch.tensor([0.5, 5.0], device="cuda")
    args = ray, rand(32, hw), rand(16, hw), src, geo, rand(views, 32), planes_, depth_range
    weights = (0.2 * rand(kernels.MLP_FLOATS)).tolist()
    lib, outs = kernels.load(torch.device("cuda")), []
    for name, grid, block in (kernels.cv_launch(hw, 64), ("mvsa_cv_fused", (-(-hw // 128), 64, 1), (128, 1, 1))):
        outs.append(torch.full((64, hw), torch.nan, device="cuda"))
        lib.launch(name, grid, block, *args, outs[-1], views, h, w, *weights)
    assert outs[1].std() > 0.1
    assert (outs[0] - outs[1]).abs().max() < 2e-2 * outs[1].abs().max()
    assert (outs[0] - outs[1]).abs().mean() < 1e-3 * outs[1].abs().mean()


@pytest.mark.parametrize(
    ("image", "network"),
    [((816, 1225), (448, 640)), ((746, 1340), (384, 640)), ((480, 640), (480, 640)), ((1920, 1080), (640, 384))],
)
def test_no_side_is_an_odd_multiple_of_16(image: tuple[int, int], network: tuple[int, int]) -> None:
    """The network's depth is much worse there."""
    assert network_size(*image, 640) == network
