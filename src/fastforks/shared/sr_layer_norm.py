"""Apply the CUDA row LayerNorm to large half-precision restoration token maps."""

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override
from fastforks.kernels import sr_norm

_MIN_ELEMENTS = 65536


def _aligned_half(x: torch.Tensor, affine: torch.Tensor) -> bool:
    return (
        affine.dtype == x.dtype and affine.device == x.device and affine.is_contiguous() and affine.data_ptr() % 8 == 0
    )


def _kernel_input(m: nn.LayerNorm, x: torch.Tensor, *, torch_order: bool) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim > 0
        and x.shape[-1:] == m.normalized_shape
        and x.numel() > _MIN_ELEMENTS
        and x.is_contiguous()
        and torch.is_inference_mode_enabled()
        and not torch.compiler.is_compiling()
        and x.data_ptr() % (16 if not torch_order and x.shape[-1] % 8 == 0 else 8) == 0
    )


def _ordered_affine(m: nn.LayerNorm, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    weight, bias = m.weight, m.bias
    if weight is not None and bias is not None and _aligned_half(x, weight) and _aligned_half(x, bias):
        return weight, bias
    return None


def _layer_norm(m: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    torch_order = len(m.normalized_shape) == 1 and m.normalized_shape[0] in sr_norm.TORCH_ORDER_CHANNELS
    if _kernel_input(m, x, torch_order=torch_order):
        if not torch_order:
            return sr_norm.layer_norm(x, m.get_buffer("_sr_weight"), m.get_buffer("_sr_bias"), m.eps)
        if (affine := _ordered_affine(m, x)) is not None:
            return sr_norm.layer_norm_ordered(x, *affine, m.eps)
    return nn.LayerNorm.forward(m, x)


def padded_layer_norm(m: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """`m(x)` with rows `sr_norm.PADDED[C]` wide, the extra channels zero: a channel-aligned conv input.

    For the torch-order widths in `sr_norm.PADDED` (one kernel writes the padded rows; `F.pad` of `m(x)` otherwise).
    """
    c = x.shape[-1]
    if _kernel_input(m, x, torch_order=True) and (affine := _ordered_affine(m, x)) is not None:
        return sr_norm.layer_norm_ordered(x, *affine, m.eps, padded=True)
    return F.pad(m(x), (0, sr_norm.PADDED[c] - c))


def fast_layer_norm(net: nn.Module, device: torch.device) -> None:
    """Install the row kernel on affine, one-dimensional LayerNorm layers."""
    sr_norm.load(device)
    for m in net.modules():
        if (
            isinstance(m, nn.LayerNorm)
            and m.weight is not None
            and m.bias is not None
            and len(m.normalized_shape) == 1
            and sr_norm.supported(m.normalized_shape[0])
        ):
            if m.normalized_shape[0] not in sr_norm.TORCH_ORDER_CHANNELS:
                m.register_buffer("_sr_weight", m.weight.detach().float(), persistent=False)
                m.register_buffer("_sr_bias", m.bias.detach().float(), persistent=False)
            override(m, _layer_norm)
