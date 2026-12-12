"""Layout passes around a float32 2-D FFT block inside a half-precision channels-last network.

cuFFT transforms contiguous NCHW planes several times faster than strided channels-last tensors, but PyTorch's
transposing copies between the two (and the de-interleave the spectral 1x1 conv needs) are slow on small GPUs: in
LaMa's Fourier unit on the Orin Nano they cost more than the FFTs. These passes move and cast with PyTorch's bits,
except the GEMM rows: fp16 spectra instead of a TF32 conv (the same 10-bit mantissa, 7x faster on the Orin Nano).

- `to_planes`: fp16 channels-last -> fp32 NCHW, `x.float().contiguous()`.
- `to_channels_last`: fp32 NCHW -> fp16 channels-last, `y.half().contiguous(memory_format=torch.channels_last)`.
- `to_channels_last(y, res)`: `res + y.half()` in the same pass (the add's bits).
- `reflect_pad`: `F.pad(x, (p,) * 4, mode="reflect")` of fp16 channels-last in one pass (8-channel groups).
- `spectrum_to_rows` / `rows_to_spectrum`: a complex64 (b, c, h, w) spectrum to fp16 (b, h, w, 2c) GEMM rows (scaled
  by a power of two) and back with bias + ReLU: the spectral 1x1 conv as an fp16 GEMM (fp32 accumulation).
- `bias_relu_`: in place `x.add_(bias.view(1, -1, 1, 1)).relu_()` of fp16 channels-last in one vectorised pass.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "cl_to_planes": "ppii",
    "planes_to_cl": "pppii",
    "reflect_pad_cl": "ppiiii",
    "spectrum_to_rows": "ppiif",
    "rows_to_spectrum": "pppiiff",
    "bias_relu_cl": "ppli",
}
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


def to_channels_last(y: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
    """`y.half().contiguous(memory_format=torch.channels_last)` for a CUDA fp32 contiguous NCHW `y` (`+ res` after)."""
    _need(y.is_cuda and y.dtype == torch.float32 and y.is_contiguous(), "to_channels_last takes contiguous CUDA fp32")
    n, c, h, w = y.shape
    if res is not None:
        _need(res.shape == y.shape and res.dtype == torch.float16, "to_channels_last: res is fp16 of y's shape")
        _need(res.is_contiguous(memory_format=torch.channels_last), "to_channels_last: res is channels-last")
    out = torch.empty((n, c, h, w), device=y.device, dtype=torch.float16, memory_format=torch.channels_last)
    load(y.device).launch("planes_to_cl", _tiles(h * w, c, n), (_TILE, _ROWS, 1), y, res, out, h * w, c)
    return out


def reflect_pad(x: torch.Tensor, p: int) -> torch.Tensor:
    """`F.pad(x, (p, p, p, p), mode="reflect")` of a CUDA fp16 channels-last `x` with channels a multiple of 8."""
    _need(x.is_cuda and x.dtype == torch.float16, "reflect_pad takes CUDA fp16")
    _need(x.is_contiguous(memory_format=torch.channels_last), "reflect_pad takes a channels-last tensor")
    n, c, h, w = x.shape
    _need(c % 8 == 0 and 0 < p < min(h, w), "reflect_pad: channels a multiple of 8, 0 < pad < height, width")
    ho, wo = h + 2 * p, w + 2 * p
    if n > _GRID_Y or ho > _GRID_Y:
        msg = f"fft_layout: {n} x {ho} is past the kernel's grid"
        raise ValueError(msg)
    out = torch.empty((n, c, ho, wo), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    grid = (-(-wo * c // 8 // _THREADS), ho, n)
    load(x.device).launch("reflect_pad_cl", grid, (_THREADS, 1, 1), x, out, h, w, c // 8, p)
    return out


def bias_relu_(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """In place `x.add_(bias.view(1, -1, 1, 1)).relu_()` (same bits) of a CUDA fp16 channels-last `x`, c % 8 == 0."""
    _need(x.is_cuda and x.dtype == torch.float16, "bias_relu_ takes CUDA fp16")
    _need(x.is_contiguous(memory_format=torch.channels_last), "bias_relu_ takes a channels-last tensor")
    c = x.shape[1]
    _need(
        c % 8 == 0 and bias.dtype == torch.float16 and bias.numel() == c, "bias_relu_: c % 8 == 0, one fp16 bias each"
    )
    n8 = x.numel() // 8
    if n8:
        grid = (min(-(-n8 // _THREADS), 8192), 1, 1)
        load(x.device).launch("bias_relu_cl", grid, (_THREADS, 1, 1), x, bias.contiguous(), n8, c // 8)
    return x


def spectrum_to_rows(f: torch.Tensor, scale: float) -> torch.Tensor:
    """fp16 `(f * scale)` of a contiguous CUDA complex64 (b, c, h, w) as (b, h, w, 2c): channel 2k + re / im."""
    _need(f.is_cuda and f.dtype == torch.complex64 and f.is_contiguous(), "spectrum_to_rows takes contiguous complex64")
    n, c, h, w = f.shape
    out = torch.empty((n, h, w, 2 * c), device=f.device, dtype=torch.float16)
    load(f.device).launch("spectrum_to_rows", _tiles(h * w, c, n), (_TILE, _ROWS, 1), f, out, h * w, c, scale)
    return out


def rows_to_spectrum(y: torch.Tensor, bias: torch.Tensor, scale: float, post: float = 1.0) -> torch.Tensor:
    """`relu(y * scale + bias) * post` (post > 0) of fp16 rows (b, h, w, 2c) as a complex64 (b, c, h, w) spectrum."""
    _need(y.is_cuda and y.dtype == torch.float16 and y.is_contiguous(), "rows_to_spectrum takes contiguous CUDA fp16")
    n, h, w, c2 = y.shape
    _need(bias.dtype == torch.float32 and bias.numel() == c2, "rows_to_spectrum: one fp32 bias per channel")
    _need(post > 0, "rows_to_spectrum: post must be positive (it moves through the ReLU)")
    c = c2 // 2
    out = torch.empty((n, c, h, w), device=y.device, dtype=torch.complex64)
    grid = _tiles(h * w, c, n)
    load(y.device).launch("rows_to_spectrum", grid, (_TILE, _ROWS, 1), y, out, bias.contiguous(), h * w, c, scale, post)
    return out
