"""ReCoVEr kernels: the motion pack keeps the border tile and flow strides; the fused ConvNeXt dwconv + LayerNorm."""

import types

import pytest
import torch

from fastforks.flow.models.recover import model as recover
from fastforks.kernels import dpt_fused, recover_motion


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


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width"), [(8, 16), (47, 156)])
def test_mask_projection_any_grid(height: int, width: int) -> None:
    """The mask GEMM matches the conv head on an aligned grid and an odd one (375 x 1242 -> 47 x 156: N % 8 == 4)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    head = torch.nn.Sequential(torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(64, 72, 1))
    head = head.cuda().half().to(memory_format=torch.channels_last)  # the model's layout (`ReCoVEr.layout`)
    recover._FUSED[:] = [dpt_fused.load(torch.device("cuda"))]
    w, b = head[2].weight.detach()[:, :, 0, 0], head[2].bias.detach()
    net = types.SimpleNamespace(upsample_weight=head, mask_weight=(0.25 * w).contiguous())
    net.mask_bias = (0.25 * b.float())[:, None]
    x = torch.randn(2, 32, height, width, device="cuda", generator=g).half().to(memory_format=torch.channels_last)
    with torch.inference_mode():
        actual = recover._mask(net, x)
        expected = 0.25 * head(x).float()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
