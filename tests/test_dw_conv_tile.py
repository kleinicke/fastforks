"""`dw_conv.dwconv_tile` (depthwise convs from shared-memory tiles) against PyTorch's conv and `dw_conv.dwconv`."""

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
    if not all(dw_conv.has_tile(device, k) for k in dw_conv.TILE_KS):
        pytest.skip("dw_conv build without the dws kernels")
    return device


def _case(dev: torch.device, c: int, h: int, w: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(dev).manual_seed(c + h + k)
    full = torch.randn(2, c + 8, h, w, device=dev, generator=gen).half().contiguous(memory_format=CL)
    weight = (torch.randn(k, k, c, device=dev, generator=gen) * 0.1).half()
    return full[:, 4 : 4 + c], weight, torch.randn(c, device=dev, generator=gen).half()  # x: a channel slice


# odd sizes past one 8 x 32 tile, a partial 16-channel block (20, 36)
@pytest.mark.parametrize(("c", "h", "w"), [(20, 9, 33), (32, 17, 70), (36, 3, 5)])
@pytest.mark.parametrize("k", [5, 7, 15])
@pytest.mark.parametrize("act", [0, 5])
def test_dwconv_tile(dev, c, h, w, k, act):  # noqa: PLR0913, PLR0917 - parametrized case
    x, weight, bias = _case(dev, c, h, w, k)
    out = torch.full((2, c + 4, h, w), 7, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    got = dw_conv.dwconv_tile(x, weight, bias, act=act, out=out[:, 4:])
    want = F.conv2d(x.float(), weight.permute(2, 0, 1)[:, None].float(), bias.float(), padding=k // 2, groups=c)
    if act:
        want = F.gelu(want)
    torch.testing.assert_close(got.float(), want, atol=2e-3, rtol=2e-3)
    assert (out[:, :4] == 7).all()
    fresh = dw_conv.dwconv_tile(x, weight, bias, act=act)
    assert fresh.is_contiguous(memory_format=CL)
    assert torch.equal(fresh, got)


@pytest.mark.parametrize("k", [5, 7])
def test_dwconv_tile_matches_dw(dev, k):
    """The tile kernel sums the taps in `dw`'s order: `dwconv` may route to it without changing a bit."""
    x, weight, bias = _case(dev, 40, 21, 45, k)
    tiled = dw_conv.dwconv_tile(x, weight, bias, act=5)
    direct = dw_conv.dwconv(x, weight, bias, (1, 1), (k // 2, k // 2), act=5, vec=4)  # an explicit vec: `dw`
    assert torch.equal(tiled, direct)
