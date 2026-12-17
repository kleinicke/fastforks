"""Memory-saving activations for layers with a disposable input."""

from __future__ import annotations

import torch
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
