"""Memory-bounded final projections of dense feature maps."""

import torch

from fastforks._core.tracing import in_onnx_export


def can_project_fp32(x: torch.Tensor) -> bool:
    """Direct output writes require eager CUDA inference and a zero-copy view of the rows."""
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.is_contiguous()
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not in_onnx_export()
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
    )


def project_fp32(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, rows_per_chunk: int) -> torch.Tensor:
    """Apply a biased FP32 linear layer to contiguous channels-last features during inference.

    Preserve the caller's GEMM shapes. Each chunk casts only its input and writes directly into the
    final allocation. Changing the chunk size can change rounding even for the same FP32 weights.
    """
    rows = x.view(-1, x.shape[-1])
    out = x.new_empty((rows.shape[0], weight.shape[0]), dtype=torch.float32)
    for start in range(0, rows.shape[0], rows_per_chunk):
        chunk = slice(start, start + rows_per_chunk)
        torch.addmm(bias, rows[chunk].float(), weight.T, out=out[chunk])
    return out.view(*x.shape[:-1], weight.shape[0])
