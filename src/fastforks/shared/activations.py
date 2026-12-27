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
    consumers. The epilogues (the fused GEMM's, else cuBLASLt's) have no autograd formula and do not apply autocast.
    """
    bias = layer.bias
    if getattr(layer, "fused", False):  # kernels mode (`conv_ops.fuse_linears`)
        from fastforks._optimize.conv_ops import RELU, lin, lin_fits  # noqa: PLC0415

        if lin_fits(x, layer.weight):
            return lin(x, layer.weight, bias, act=RELU)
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
    y = torch._addmm_activation(bias, x.view(-1, x.shape[-1]), layer.weight.t())  # noqa: SLF001
    return y.view(*x.shape[:-1], y.shape[-1])


def linear_gelu(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """`F.gelu(layer(x))`; one GEMM in kernels mode (`conv_ops.fuse_linears`)."""
    if (fused := vars(layer).get("fused")) is None:
        return F.gelu(layer(x))
    from fastforks._optimize.conv_ops import GELU  # noqa: PLC0415

    return fused(x, layer.weight, layer.bias, act=GELU)
