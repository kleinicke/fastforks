"""Layout passes around a float32 2-D FFT block inside a half-precision channels-last network.

cuFFT transforms contiguous NCHW planes several times faster than strided channels-last tensors, but PyTorch's
transposing copies between the two (and the de-interleave the spectral 1x1 conv needs) are slow on small GPUs: in
LaMa's Fourier unit on the Orin Nano they cost more than the FFTs. These passes only move and cast (same bits).

- `to_planes`: fp16 channels-last -> fp32 NCHW, `x.float().contiguous()`.
- `to_channels_last`: fp32 NCHW -> fp16 channels-last, `y.half().contiguous(memory_format=torch.channels_last)`.
- `interleave_bias_relu`: a conv's planar (b, 2c, ...) output, channel `2 * k + r` (r: real, imaginary), to
  interleaved (b, c, ..., 2) with `relu(v + bias)`, ready for `torch.view_as_complex`.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"cl_to_planes": "ppii", "planes_to_cl": "ppii", "interleave_bias_relu": "pppii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

_TILE, _ROWS, _THREADS = 32, 8, 256
_GRID_Y = 65535


def _need(ok: bool, what: str) -> None:  # noqa: FBT001
    if not ok:
        msg = f"fft_layout: {what}"
        raise ValueError(msg)


def _tiles(p: int, c: int, n: int) -> tuple[int, int, int]:
    grid = (-(-c // _TILE), -(-p // _TILE), n)
    if grid[1] > _GRID_Y or n > _GRID_Y:
        msg = f"fft_layout: {n} x {c} x {p} is past the kernel's grid"
        raise ValueError(msg)
    return grid


def to_planes(x: torch.Tensor) -> torch.Tensor:
    """`x.float().contiguous()` for a CUDA fp16 channels-last `x`."""
    _need(x.is_cuda and x.dtype == torch.float16, "to_planes takes CUDA fp16")
    _need(x.is_contiguous(memory_format=torch.channels_last), "to_planes takes a channels-last tensor")
    n, c, h, w = x.shape
    out = torch.empty((n, c, h, w), device=x.device, dtype=torch.float32)
    load(x.device).launch("cl_to_planes", _tiles(h * w, c, n), (_TILE, _ROWS, 1), x, out, h * w, c)
    return out


def to_channels_last(y: torch.Tensor) -> torch.Tensor:
    """`y.half().contiguous(memory_format=torch.channels_last)` for a CUDA fp32 contiguous NCHW `y`."""
    _need(y.is_cuda and y.dtype == torch.float32 and y.is_contiguous(), "to_channels_last takes contiguous CUDA fp32")
    n, c, h, w = y.shape
    out = torch.empty((n, c, h, w), device=y.device, dtype=torch.float16, memory_format=torch.channels_last)
    load(y.device).launch("planes_to_cl", _tiles(h * w, c, n), (_TILE, _ROWS, 1), y, out, h * w, c)
    return out


def interleave_bias_relu(y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """`relu(y + bias)` of a contiguous fp32 (b, 2c, *spatial) as (b, c, *spatial, 2): channel 2k + r -> [k, ..., r]."""
    _need(
        y.is_cuda and y.dtype == torch.float32 and y.is_contiguous(), "interleave_bias_relu takes contiguous CUDA fp32"
    )
    _need(bias.dtype == torch.float32 and bias.numel() == y.shape[1], "interleave_bias_relu: one fp32 bias per channel")
    n, c2, *spatial = y.shape
    p = y[0, 0].numel()
    if n > _GRID_Y or c2 // 2 > _GRID_Y:
        msg = f"fft_layout: {n} x {c2} is past the kernel's grid"
        raise ValueError(msg)
    out = torch.empty((n, c2 // 2, *spatial, 2), device=y.device, dtype=torch.float32)
    grid = (-(-p // _THREADS), c2 // 2, n)
    load(y.device).launch("interleave_bias_relu", grid, (_THREADS, 1, 1), y, out, bias.contiguous(), p, c2 // 2)
    return out
