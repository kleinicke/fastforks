"""`dw_conv.dwconv_tile` (large depthwise convs from shared-memory tiles) against PyTorch's conv."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import dw_conv

pytestmark = pytest.mark.gpu
CL = torch.channels_last


@pytest.fixture
def dev():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    if not dw_conv.has_tile(device, 15):
        pytest.skip("dw_conv build without dws_k15")
    return device


# odd sizes past one 8 x 32 tile, a partial 16-channel block (20, 36), a channel slice
@pytest.mark.parametrize(("c", "h", "w"), [(20, 9, 33), (32, 17, 70), (36, 3, 5)])
@pytest.mark.parametrize("act", [0, 5])
def test_dwconv_tile(dev, c, h, w, act):
    gen = torch.Generator(dev).manual_seed(c + h)
    full = torch.randn(2, c + 8, h, w, device=dev, generator=gen).half().contiguous(memory_format=CL)
    x = full[:, 4 : 4 + c]
    weight = (torch.randn(c, 1, 15, 15, device=dev, generator=gen) * 0.1).half()
    bias = torch.randn(c, device=dev, generator=gen).half()
    got = dw_conv.dwconv_tile(x, weight[:, 0].permute(1, 2, 0).contiguous(), bias, act=act)
    want = F.conv2d(x.float(), weight.float(), bias.float(), padding=7, groups=c)
    if act:
        want = F.gelu(want)
    assert got.is_contiguous(memory_format=CL)
    torch.testing.assert_close(got.float(), want, atol=2e-3, rtol=2e-3)
