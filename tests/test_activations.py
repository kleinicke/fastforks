"""Private CUDA activation storage stays opt-in and does not change tracing or gradients."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks.shared.activations import InplaceGELU, linear_relu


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


@pytest.mark.parametrize("bias", [True, False])
def test_linear_relu_override_keeps_gradients(*, bias: bool) -> None:
    layer = torch.nn.Linear(32, 16, bias=bias)
    x = torch.randn(2, 5, 32, requires_grad=True)
    expected = layer(x).relu()
    override(layer, linear_relu)
    actual = layer(x)
    assert torch.equal(actual, expected)
    inputs = (x, *layer.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs))


@pytest.mark.gpu
@pytest.mark.parametrize(("dtype", "width", "hidden"), [(torch.float16, 256, 2048), (torch.float32, 2, 256)])
def test_linear_relu_cuda_inference(dtype: torch.dtype, width: int, hidden: int) -> None:
    layer = torch.nn.Linear(width, hidden, device="cuda", dtype=dtype)
    override(layer, linear_relu)
    with torch.inference_mode():
        x = torch.randn(2, 49, width, device="cuda", dtype=dtype)
        for t in (x, x.transpose(0, 1), x[:, :24], x[:, :0]):
            assert torch.equal(layer(t), F.linear(t, layer.weight, layer.bias).relu())
        with torch.autocast("cuda"):
            expected = F.linear(x.float(), layer.weight, layer.bias).relu()
            torch.testing.assert_close(layer(x.float()), expected, rtol=0, atol=0)
