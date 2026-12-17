"""Private CUDA activation storage stays opt-in and does not change tracing or gradients."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.shared.activations import InplaceGELU


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_preserves_autograd_and_cpu_input(approximate: str) -> None:
    layer = InplaceGELU(approximate=approximate)
    x = torch.linspace(-5, 5, 83, requires_grad=True)
    y = layer(input=x)
    expected = F.gelu(x, approximate=approximate)
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(y, expected)
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])
    with torch.inference_mode():
        assert layer(x).data_ptr() != x.data_ptr()


@pytest.mark.gpu
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_reuses_only_inference_cuda_storage(approximate: str) -> None:
    layer = InplaceGELU(approximate=approximate)
    x = torch.randn(2, 128, 9, 15, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    x.requires_grad_()
    assert layer(x).data_ptr() != x.data_ptr()
    with torch.inference_mode():
        expected = F.gelu(x, approximate=approximate)
        result = layer(x)
        assert result.data_ptr() == x.data_ptr()
        assert result.is_contiguous(memory_format=torch.channels_last)
        assert torch.equal(result, expected)
