"""ReCoVEr kernels: the motion pack keeps the border tile and flow strides; the fused ConvNeXt dwconv + LayerNorm."""

import pytest
import torch

from fastforks.kernels import recover_motion


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width"), [(5, 5), (9, 13)])
def test_recover_motion_pack(height: int, width: int) -> None:

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float16, device="cuda")

    motion = sample(2, 126, height, width)
    tile = sample(1, 126, 5, 5)
    flow = sample(2, 4, height, width * 2)[:, ::2, :, 1::2]
    rows = [0, 1, *([2] * (height - 4)), 3, 4]
    cols = [0, 1, *([2] * (width - 4)), 3, 4]
    expected = torch.cat(((motion + tile[:, :, rows][:, :, :, cols]).relu(), flow), dim=1)
    actual = recover_motion.pack(motion, tile, flow)
    assert actual.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("channels", "height", "width"), [(96, 9, 13), (384, 4, 37), (768, 8, 5)])
@pytest.mark.parametrize("tile", [None, 8, 16, 32])
def test_dwconv7_layer_norm_matches_conv_and_norm(channels: int, height: int, width: int, tile: int | None) -> None:
    """Every tile width (incl. a ragged last tile and a C % 64 == 32 half warp) matches conv + bias + LayerNorm."""
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(2, channels, height, width, device="cuda", generator=g).half()
    x = x.contiguous(memory_format=torch.channels_last)
    weight = (torch.randn(channels, 1, 7, 7, device="cuda", generator=g) * 0.1).half()
    bias = (torch.randn(channels, device="cuda", generator=g) * 0.1).half()
    norm = torch.nn.LayerNorm(channels, eps=1e-6, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        norm.weight.normal_(1, 0.2, generator=g)
        norm.bias.normal_(0, 0.2, generator=g)
        conv = torch.nn.functional.conv2d(x, weight, bias, padding=3, groups=channels)
        expected = torch.nn.functional.layer_norm(conv.permute(0, 2, 3, 1), (channels,), norm.weight, norm.bias, 1e-6)
        taps = weight[:, 0].float().permute(1, 2, 0).reshape(49, channels).contiguous()
        actual = recover_motion.dwconv7_layer_norm(x, taps, bias, norm, tile)
    torch.testing.assert_close(actual, expected, rtol=0, atol=8e-3)
