"""Large CPU image percentiles follow the installed torch.quantile, including its rounding."""

import pytest
import torch

from fastforks.shared.percentile import percentiles


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [17, 8192, 10769, 50001])
@pytest.mark.parametrize("scalar", [False, True])
def test_percentiles_match_torch_on_strided_and_tied_values(dtype, size, scalar):
    gen = torch.Generator().manual_seed(7)
    values = torch.randn((size, 3), dtype=dtype, generator=gen).T
    values[1].clamp_(min=0)
    values[2].fill_(4)
    before = values.clone()
    levels = 0.995 if scalar else values.new_tensor([0.99, 0, 0.005, 0.5, 0.99, 1, 0.02, 0.98])
    want = torch.quantile(values, levels, dim=-1)
    torch.testing.assert_close(percentiles(values, levels), want, rtol=0, atol=0)
    torch.testing.assert_close(values, before, rtol=0, atol=0)


def test_nonfinite_samples_follow_torch_per_row():
    values = torch.arange(30000, dtype=torch.float32).reshape(3, -1)
    values[1, 3] = torch.nan
    values[2, -1] = torch.inf
    q = values.new_tensor([0.01, 0.99])
    torch.testing.assert_close(percentiles(values, q), torch.quantile(values, q, dim=-1), equal_nan=True)


def test_percentiles_preserve_gradients():
    values = torch.linspace(0, 1, 8193, requires_grad=True)
    q = values.new_tensor([0.02, 0.98], requires_grad=True)
    got = percentiles(values, q)
    want = torch.quantile(values, q)
    actual = torch.autograd.grad(got.sum(), (values, q))
    expected = torch.autograd.grad(want.sum(), (values, q))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
