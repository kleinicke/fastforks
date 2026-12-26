"""The convolutions' memory layout per device, and layout conversions faster than torch's strided copy."""

from __future__ import annotations

import platform

import torch

NCHW_GEMM_CHANNELS = (8, 512)  # fixed: the identity GEMM's C x C work grows with C; 160 / 320 channels measured


def conv_layout(device: torch.device | str) -> torch.memory_format:
    """The faster layout of a float32 or float16 convolution network: channels-last on CUDA and x86 CPUs.

    oneDNN gains 2 to 30 % with it on x86. On ARM CPUs depthwise convolutions fall to `_slow_conv2d` (YuNet 9x).
    """
    kind = torch.device(device).type
    last = kind == "cuda" or (kind == "cpu" and platform.machine().lower() in {"x86_64", "amd64"})
    return torch.channels_last if last else torch.contiguous_format


def nchw(x: torch.Tensor) -> torch.Tensor:
    """`x.contiguous()`: a 4-D channels-last tensor as NCHW, the same values.

    torch's strided copy moves a channels-last fp16 / bf16 CUDA map at ~40 GB/s (160 x 512 x 752: 10.9 ms); as the
    identity GEMM `eye(C) @ x^T` it takes 1.8 ms. Each output is one product with 1 plus zeros, so finite values come
    out exactly (a non-finite value would turn the channels of its pixel into NaN).
    """
    lo, hi = NCHW_GEMM_CHANNELS
    if not (
        x.is_cuda
        and x.dtype in {torch.float16, torch.bfloat16}
        and x.dim() == 4  # noqa: PLR2004 - BCHW
        and lo <= x.shape[1] <= hi
        and x.shape[1] % 8 == 0
        and not x.is_contiguous()
        and x.is_contiguous(memory_format=torch.channels_last)
        and not (torch.compiler.is_compiling() or torch.compiler.is_exporting())
    ):
        return x.contiguous()
    b, c, h, w = x.shape
    eye = torch.eye(c, device=x.device, dtype=x.dtype)
    return torch.matmul(eye, x.permute(0, 2, 3, 1).reshape(b, h * w, c).transpose(1, 2)).view(b, c, h, w)


def pixel_unshuffle(x: torch.Tensor, r: int) -> torch.Tensor:
    """`F.pixel_unshuffle(x, r)`, channels-last for a channels-last `x`, the same values.

    torch gathers a channels-last input into an NCHW output with an uncoalesced strided copy: MegaFlow's head,
    [2, 64, 540, 960] fp16 by 4, 9.1 ms; written channels-last (channel `c r^2 + i r + j` innermost) it is one dense
    6-D permute copy (head fuse prefix 14.1 -> 3.3 ms with the channels-last interpolate after it).
    """
    if x.dim() != 4 or x.is_contiguous() or not x.is_contiguous(memory_format=torch.channels_last):  # noqa: PLR2004
        return torch.nn.functional.pixel_unshuffle(x, r)
    n, c, h, w = x.shape
    y = x.permute(0, 2, 3, 1).reshape(n, h // r, r, w // r, r, c).permute(0, 1, 3, 5, 2, 4).contiguous()
    return y.view(n, h // r, w // r, c * r * r).permute(0, 3, 1, 2)


def sdpa_mask(mask: torch.Tensor) -> torch.Tensor:
    """`mask` (a fixed additive attention bias) as a view whose rows start at 16-element multiples, the same values.

    SDPA's memory-efficient CUDA kernel needs that alignment and otherwise pads the mask on every call: TinyViT's
    49-token windows, 22 instead of 36 us of host time and ~2 us less GPU time per call. Other devices: `mask`.
    """
    n = mask.shape[-1]
    if not mask.is_cuda or n % 16 == 0:
        return mask
    padded = mask.new_zeros((*mask.shape[:-1], -(-n // 16) * 16))
    padded[..., :n] = mask
    return padded[..., :n]
