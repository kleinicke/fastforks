"""fft_layout: the layout passes against PyTorch, bit for bit (CUDA, a built library)."""

import pytest
import torch

from fastforks.kernels import fft_layout

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]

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


@pytest.mark.parametrize("shape", SHAPES)
def test_to_channels_last_residual(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    y = torch.randn(shape, device="cuda") * 30
    res = (torch.randn(shape, device="cuda") * 30).half().contiguous(memory_format=torch.channels_last)
    assert torch.equal(fft_layout.to_channels_last(y, res), res + y.half())


@pytest.mark.parametrize(("shape", "p"), [((1, 384, 135, 240), 1), ((2, 64, 9, 13), 3), ((1, 8, 2, 2), 1)])
def test_reflect_pad(shape: tuple[int, ...], p: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda").half().contiguous(memory_format=torch.channels_last)
    out = fft_layout.reflect_pad(x, p)
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, torch.nn.functional.pad(x, (p,) * 4, mode="reflect"))


@pytest.mark.parametrize("shape", [(1, 64, 37, 53), (2, 8, 5, 3)])
def test_bias_relu(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda").half().contiguous(memory_format=torch.channels_last)
    bias = torch.randn(shape[1], device="cuda").half()
    want = x.clone().add_(bias.view(1, -1, 1, 1)).relu_()
    assert torch.equal(fft_layout.bias_relu_(x, bias), want)


def test_rejects_wrong_layout() -> None:
    x = torch.randn(1, 8, 4, 4, device="cuda").half()  # NCHW, not channels-last
    with pytest.raises(ValueError, match="channels-last"):
        fft_layout.to_planes(x)


@pytest.mark.parametrize("shape", [(1, 192, 135, 121), (2, 5, 7, 33)])
def test_spectrum_rows_round_trip(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    f = torch.randn(shape, device="cuda", dtype=torch.complex64) * 100
    rows = fft_layout.spectrum_to_rows(f, 1 / 16)
    b, c, h, w = shape
    ref = (torch.view_as_real(f) / 16).permute(0, 2, 3, 1, 4).reshape(b, h, w, 2 * c).half()
    assert torch.equal(rows, ref)
    bias = torch.randn(2 * c, device="cuda")
    out = fft_layout.rows_to_spectrum(rows, bias, 16.0)
    want = (rows.float() * 16 + bias).relu().view(b, h, w, c, 2).permute(0, 3, 1, 2, 4).contiguous()
    assert torch.equal(torch.view_as_real(out), want)
    post = fft_layout.rows_to_spectrum(rows, bias, 16.0, 0.25)  # a power of two: exact
    assert torch.equal(torch.view_as_real(post), want * 0.25)
