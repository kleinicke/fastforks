"""`cnn_kernels.fuse_sequentials`: which conv -> BatchNorm -> activation runs it fuses (CPU, structure only)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, FusedConvBN


def _convbn() -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(4, 4, 3, padding=1, bias=False), nn.BatchNorm3d(4))


def test_nested_relu_joins_the_epilogue() -> None:
    net = nn.Sequential(_convbn(), nn.ReLU(inplace=True), _convbn(), nn.Sigmoid(), _convbn())
    assert cnn_kernels.fuse_sequentials(net) == 3
    first, second, third = net[0][0], net[2][0], net[4][0]
    assert isinstance(first, FusedConvBN)
    assert isinstance(second, FusedConvBN)
    assert isinstance(third, FusedConvBN)
    assert first.act == ACT["relu"]
    assert isinstance(net[1], nn.Identity)
    assert second.act == 0  # sigmoid in fp32 would round differently: stays a module
    assert isinstance(net[3], nn.Sigmoid)
    assert third.act == 0


def test_nested_mish_joins_the_epilogue() -> None:
    net = nn.Sequential(_convbn(), nn.Mish())
    assert cnn_kernels.fuse_sequentials(net) == 1
    assert net[0][0].act == ACT["mish"]
    assert isinstance(net[1], nn.Identity)


def test_timm_block_becomes_convs_with_its_norms_and_skip() -> None:
    """An inverted residual (conv, BatchNormAct2d pairs, a skip) has no norm and no add of its own any more."""
    blocks = pytest.importorskip("timm.models._efficientnet_blocks")
    block = blocks.InvertedResidual(8, 8, exp_ratio=2.0, act_layer=nn.SiLU).eval()
    cnn_kernels.patch_norms(block)
    fused = [m for m in block.modules() if isinstance(m, FusedConvBN)]
    assert [m.act for m in fused] == [ACT["silu"], ACT["silu"], 0]
    assert not any(isinstance(m, nn.BatchNorm2d) for m in block.modules())
    assert block.forward.__func__ is cnn_kernels._skip_forward


def test_flat_run_keeps_its_activation() -> None:
    net = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU6(), nn.ReLU())
    assert cnn_kernels.fuse_sequentials(net) == 1
    assert isinstance(net[0], FusedConvBN)
    assert net[0].act == ACT["relu6"]
    assert isinstance(net[3], nn.ReLU)  # a second activation is not a nested run's


def test_conv_residual_needs_a_plain_fused_run() -> None:
    net = nn.Sequential(_convbn(), nn.ReLU())
    cnn_kernels.fuse_sequentials(net)  # the ReLU joins: the run now has an activation
    x = torch.zeros(1, 4, 2, 2, 2)
    with pytest.raises(TypeError, match="without activation"):
        cnn_kernels.conv_residual(net, x, x)
    with pytest.raises(TypeError, match="FusedConvBN"):
        cnn_kernels.conv_residual(nn.Sequential(nn.ReLU()), x, x)
