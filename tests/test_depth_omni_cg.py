"""Omni-DC backbone, solver and depth propagation checks."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from fastforks.depth.models.omni_dc.model import _SCALES, _prepare_pvt, prepare
from fastforks.depth.models.omni_dc.net import Block, OmniDCNet, ResBlock, normal_op
from fastforks.kernels import cudnn_hacc, omni_cg


@pytest.mark.gpu
@pytest.mark.parametrize(("batch", "height", "width"), [(1, 8, 12), (2, 36, 60), (1, 120, 208)])
def test_fused_normal_operator(batch: int, height: int, width: int) -> None:
    direction = torch.randn((batch, 1, height, 2 * width), device="cuda")[..., ::2]
    diagonal = torch.rand_like(direction)
    actual = omni_cg.apply(direction, diagonal)
    expected = normal_op(direction, diagonal)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("batch", "height", "width", "layout"),
    [
        (1, 7, 13, torch.contiguous_format),
        (2, 32, 77, torch.channels_last),
    ],
)
def test_fused_depth_propagation(batch: int, height: int, width: int, layout: torch.memory_format) -> None:
    """The six deformable updates use strided affinities, zero borders and sparse depth reinjection."""
    gen = torch.Generator("cuda").manual_seed(11)
    shape = (batch, 1, height, width)
    depth = torch.rand(shape, device="cuda", generator=gen).mul_(8)
    sparse = torch.rand(shape, device="cuda", generator=gen).mul_(4)
    sparse[..., ::2, ::2] = 0
    conf = torch.randn(shape, device="cuda", generator=gen)
    offsets = torch.randn((batch, 90, height, width), device="cuda", generator=gen)
    offsets[:, :60].mul_(12)
    offsets = offsets.contiguous(memory_format=layout)
    net = cast("OmniDCNet", SimpleNamespace(prop_layer=SimpleNamespace(conv_offset_aff=torch.nn.Identity())))
    expected = OmniDCNet.spn(net, depth, offsets, sparse, conf)
    carry = conf.sigmoid() * sparse.sign()
    actual = omni_cg.propagate(depth, offsets, 1 - carry, carry * sparse)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(("channels", "stride"), [(64, 1), (128, 2)])
@torch.inference_mode()
def test_fused_stem(channels: int, stride: int) -> None:
    """The projected skip follows the stride of the first convolution, even on odd grids."""
    from fastforks.shared.bn_fold import fuse_conv_bn  # noqa: PLC0415

    block = ResBlock(64, channels, stride).eval()
    block.conv1 = fuse_conv_bn(block.conv1, block.bn1)
    block.conv2 = fuse_conv_bn(block.conv2, block.bn2)
    block.bn1 = block.bn2 = torch.nn.Identity()
    block = block.cuda().half().to(memory_format=torch.channels_last)
    x = torch.randn(2, 64, 35, 29, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    want = block(x)
    cudnn_hacc.load(x.device)
    cudnn_hacc.route_convs(block.modules())
    got = cudnn_hacc.resnet_block(block, x)
    torch.testing.assert_close(got, want, atol=0.004, rtol=0.003)


@pytest.mark.gpu
@torch.inference_mode()
def test_pvt_precision() -> None:
    """The residual stream may exceed the fp16 range: the convs run on scaled features, close to the float32 block."""
    dim = 320
    torch.manual_seed(0)
    block = Block(dim, 5, 4, 2).eval().cuda().to(memory_format=torch.channels_last)
    block.resblock.bn1 = block.resblock.bn2 = torch.nn.Identity()
    for conv in (block.resblock.conv1, block.resblock.conv2):
        conv.bias = torch.nn.Parameter(torch.randn(dim, device="cuda"))
    block.resblock.conv1.weight.data *= _SCALES[dim]  # a folded BatchNorm's
    x = torch.randn(2, 16 * 24, dim, device="cuda") * 1e6
    want = block(x, 16, 24)
    cudnn_hacc.load(x.device)
    _prepare_pvt(block)
    cudnn_hacc.route_convs(block.modules())
    out = block(x, 16, 24)
    assert out.dtype == torch.float32
    assert (out - want).abs().mean() < 1e-3 * want.abs().mean()


def test_a_prompt_of_another_size_keeps_its_samples() -> None:
    """Enlarged: every sample once, at the pixel under its centre; shrunk: the nearest surface of those that meet."""
    image = torch.zeros(1, 3, 64, 96)
    d = torch.arange(1.0, 7.0).view(1, 1, 2, 3)
    d[0, 0, 1, 1] = float("nan")
    out = prepare(image, d)[1][0, 0]
    assert out.count_nonzero() == 5
    assert [out[16, 16], out[16, 48], out[16, 80], out[48, 16], out[48, 80]] == [1, 2, 3, 4, 6]
    sparse = torch.zeros(1, 1, 256, 384)
    sparse[0, 0, 5, 9], sparse[0, 0, 6, 10], sparse[0, 0, 255, 383] = 3.0, 2.0, 7.0
    out = prepare(image, sparse)[1][0, 0]
    assert out.count_nonzero() == 2
    assert (out[1, 2], out[63, 95]) == (2, 7)
