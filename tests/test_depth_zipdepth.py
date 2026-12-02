"""ZipDepth: the fused network equals the training-form one, grouped 1x1 convs densify exactly, sizes as upstream."""

from __future__ import annotations

import copy

import pytest
import torch

from fastforks.depth.models.zipdepth.model import densify_grouped
from fastforks.depth.models.zipdepth.net import ZipDepth, fuse
from fastforks.depth.models.zipdepth.params import network_size


def _random_net(*, unfold: bool) -> ZipDepth:
    torch.manual_seed(0)
    net = ZipDepth([16, 32, 64, 128], [1, 2, 1, 1], 16, 8, unfold=unfold)
    for m in net.modules():  # non-trivial batch-norm statistics and affine parameters
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, 0.3)
            m.running_var.uniform_(0.5, 1.5)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.normal_(0, 0.3)
    return net.eval()


@pytest.mark.parametrize("unfold", [True, False])
def test_fuse_is_exact(*, unfold: bool) -> None:
    net = _random_net(unfold=unfold)
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        want = net(x)
        got = fuse(copy.deepcopy(net))(x)
    assert want.shape == got.shape
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("unfold", [True, False])
def test_densify_grouped_is_exact(*, unfold: bool) -> None:
    net = fuse(_random_net(unfold=unfold))
    grouped = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d) and m.groups > 1 and m.kernel_size == (1, 1)]
    assert grouped  # the network has some, or the test checks nothing
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        want = net(x)
        dense = copy.deepcopy(net)
        densify_grouped(dense)
        got = dense(x)
    assert not any(m.groups > 1 and m.kernel_size == (1, 1) for m in dense.modules() if isinstance(m, torch.nn.Conv2d))
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("hw", "short", "want"),
    [((480, 640), 384, (384, 512)), ((1080, 1920), 384, (384, 672)), ((100, 100), 384, (384, 384))],
)
def test_network_size(hw: tuple[int, int], short: int, want: tuple[int, int]) -> None:
    assert network_size(*hw, short) == want
    assert all(s % 32 == 0 for s in network_size(*hw, short))
