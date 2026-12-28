"""A depthwise convolution of 15 x 15 taps with a GELU behind it, as tensor-core products (`dw_conv15.cu`)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library

TAPS = 15
_LEFT, _ROW = (16, 48) if torch.version.hip else (0, 16)  # zeros before a row's taps in `order`, values of a row
SIGNATURES = {"dw15": "ppppiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def order(weight: torch.Tensor) -> torch.Tensor:
    """The taps `[C, 15, 15]` as `gelu_conv` reads them, in fp16."""
    room = _ROW - TAPS
    return torch.stack([F.pad(weight.half(), (left, room - left)) for left in (_LEFT, _LEFT + 1)], 2).flatten(2)


def gelu_conv(x: torch.Tensor, taps: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """`gelu(conv(x) + bias)` of a channels-last fp16 map `[N, C, H, W]`, C a multiple of 8, padded by 7 zeros."""
    n, c, h, w = x.shape
    fits = taps.shape == (c, TAPS, 2 * _ROW) and bias.shape == (c,) and taps.is_contiguous() and bias.is_contiguous()
    if not (fits and x.dtype is taps.dtype is bias.dtype is torch.float16 and c % 8 == 0 and x.is_cuda):
        msg = (
            f"dw_conv15: x {tuple(x.shape)} {x.dtype}, taps {tuple(taps.shape)} {taps.dtype}, bias {tuple(bias.shape)}"
        )
        raise ValueError(msg)
    x = x.contiguous(memory_format=torch.channels_last)
    x = x.clone() if x.data_ptr() % 16 else x
    y = torch.empty_like(x)
    if y.numel():
        load(x.device).launch("dw15", (c // 8, -(-w // 16), n * -(-h // 32)), (128, 1, 1), x, taps, bias, y, h, w, c)
    return y
