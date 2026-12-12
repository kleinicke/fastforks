"""fft_layout: the layout passes against PyTorch, bit for bit (CUDA, a built library)."""

import pytest
import torch

from fastforks.kernels import fft_layout

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

SHAPES = [(1, 192, 135, 240), (2, 40, 17, 33), (1, 3, 1, 1), (3, 64, 31, 32)]


@pytest.mark.parametrize("shape", SHAPES)
def test_to_planes(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda").half().contiguous(memory_format=torch.channels_last)
    out = fft_layout.to_planes(x)
    assert out.is_contiguous()
    assert torch.equal(out, x.float().contiguous())


@pytest.mark.parametrize("shape", SHAPES)
def test_to_channels_last(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    y = torch.randn(shape, device="cuda") * 300
    out = fft_layout.to_channels_last(y)
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, y.half())


@pytest.mark.parametrize("shape", [(1, 384, 135, 121), (2, 6, 5, 7), (1, 2, 1, 300)])
def test_interleave_bias_relu(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    y = torch.randn(shape, device="cuda")
    bias = torch.randn(shape[1], device="cuda")
    out = fft_layout.interleave_bias_relu(y, bias)
    b, c2, h, w = shape
    ref = (y + bias.view(1, -1, 1, 1)).relu().view(b, c2 // 2, 2, h, w).permute(0, 1, 3, 4, 2)
    assert out.shape == (b, c2 // 2, h, w, 2)
    assert torch.equal(out, ref)


def test_rejects_wrong_layout() -> None:
    x = torch.randn(1, 8, 4, 4, device="cuda").half()  # NCHW, not channels-last
    with pytest.raises(ValueError, match="channels-last"):
        fft_layout.to_planes(x)
