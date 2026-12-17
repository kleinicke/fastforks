"""Memory-saving activations for inference."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class InplaceGELU(nn.GELU):
    """Reuse the input on eager CUDA inference paths where the caller owns the last use.

    Install only after a private intermediate such as a convolution or normalization.
    Keep the standard out-of-place operator for gradients, tracing and export.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - nn.GELU keyword
        """Apply GELU with the original approximation and rounding."""
        if input.is_cuda and not (torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing()):
            return torch.ops.aten.gelu_(input, approximate=self.approximate)
        return super().forward(input)


def linear_relu(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Apply a biased linear layer and ReLU in one CUDA GEMM for inference.

    ReLU commutes with rounding for finite values. Call only where the linear output has no other
    consumers. The cuBLASLt epilogue has no autograd formula and does not apply autocast.
    """
    bias = layer.bias
    if (
        bias is None
        or not x.is_cuda
        # F.linear may round the product before the bias on strided inputs.
        or not x.is_contiguous()
        or not x.numel()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch.is_autocast_enabled("cuda")
    ):
        return F.relu(F.linear(x, layer.weight, bias))
    rows = x.reshape(-1, x.shape[-1])
    y = torch._addmm_activation(bias, rows, layer.weight.t())  # noqa: SLF001 - cuBLASLt ReLU epilogue
    return y.view(*x.shape[:-1], y.shape[-1])
