"""`F.grid_sample` without cuDNN's batch limit.

PyTorch sends 4-D bilinear / zeros / `align_corners=True` samples to cuDNN's grid sampler, which raises
CUDNN_STATUS_NOT_SUPPORTED for more than `65535 * max(1, 1024 // (roundup4(C) * roundup4(W_out)))` batch rows when the
output has one row (`H_out == 1`, the `[N, C, 1, W]` correlation / cost lookups of the stereo nets, `N` = pixels; fit
exact at N_max and N_max + 1 for six shapes, fp32 and fp16, cuDNN 9.24; 65535 is CUDA's grid y limit). A 4K RAFT
lookup has ~500k rows. `grid_sample` runs those calls on PyTorch's native kernel (as fast as cuDNN at these sizes)
and every other call through `F.grid_sample` unchanged, so the result at sizes cuDNN takes is bit-identical.
`torch.compile` needs the switch too (its fake-tensor trace of `F.grid_sample` fails on the same batches; the size
check is a shape guard). CUDA exports always use the native operator: cuDNN's sampler cannot be decomposed for
ONNX with dynamic shapes, and a check on a dynamic dimension would constrain it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy
from fastforks._core.tracing import in_onnx_export

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

_GRID_Y_MAX = 65535
MPS_INPUT_BYTES = 512 << 20
"""Input bytes from which an eager MPS `grid_sample` runs in batch blocks of this size (the rows are independent)."""
_NCHW = 4


def cudnn_max_rows(channels: int, h_out: int, w_out: int) -> int:
    """Largest batch cuDNN's grid sampler takes (measured fit for `h_out == 1`, else the minimum over all shapes)."""
    # Empty grids occur when a detector returns no keypoints. Use the native
    # sampler for empty outputs, including under autocast.
    if not channels or not h_out or not w_out:
        return 0
    if h_out != 1:
        return _GRID_Y_MAX
    return _GRID_Y_MAX * max(1, 1024 // (-(-channels // 4) * 4 * (-(-w_out // 4) * 4)))


# RTX 5060 Ti. At 7488 centres, splitting the axes saved time for 9 x 9 windows but
# cost 0.7 ms per RAFT Small call at 7 x 7. A 720p 7 x 7 lookup benefits too.
_MIN_WINDOW_SAMPLES = 512 * 1024


def separable_windows(coords: torch.Tensor, radius: int) -> bool:
    """Use axis-wise normalization in eager CUDA lookups. Keep traced and exported sampler graphs unchanged."""
    if not coords.is_cuda or torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export():
        return False
    return coords.numel() // 2 * (2 * radius + 1) ** 2 >= _MIN_WINDOW_SAMPLES


def correlation_grid(
    centres: torch.Tensor,
    offsets: torch.Tensor,
    size: tuple[int, int],
    *,
    multiply: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Normalized square windows for align_corners=True, with x offsets on the first window axis.

    Each row in centres is an (x, y) pair. For a side of nine, normalize 18 coordinates per centre
    and expand only at the final stack. AllTracker multiplies by a reciprocal and rounds the grid
    to the correlation dtype. RAFT divides after doubling. Preserve each order at pixel boundaries.
    """
    h, w = size
    x, y = (centres.reshape(-1, 2, 1) + offsets).unbind(1)
    if multiply:
        x = x * (2 / max(w - 1, 1)) - 1
        y = y * (2 / max(h - 1, 1)) - 1
    else:
        x = 2 * x / (w - 1) - 1
        y = 2 * y / (h - 1) - 1
    if dtype is not None:
        x, y = x.to(dtype), y.to(dtype)
    return torch.stack(torch.broadcast_tensors(x[:, :, None], y[:, None, :]), dim=-1)


def grid_sample(
    input: torch.Tensor,  # noqa: A002 (the name of F.grid_sample's argument)
    grid: torch.Tensor,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool | None = None,
) -> torch.Tensor:
    """`F.grid_sample` (options by keyword), using the native operator for CUDA exports and oversized batches."""
    if (
        align_corners
        and mode == "bilinear"
        and padding_mode == "zeros"
        and input.is_cuda
        and input.dim() == _NCHW
        and (
            torch.compiler.is_exporting()
            or in_onnx_export()
            or (
                not torch.jit.is_tracing()
                and input.shape[0] > cudnn_max_rows(input.shape[1], grid.shape[1], grid.shape[2])
            )
        )
    ):
        # the direct call skips autocast's fp32 cast of grid_sample; do it here
        if torch.is_autocast_enabled(input.device.type):
            input, grid = input.float(), grid.float()  # noqa: A001
        return torch.grid_sampler_2d(
            input, grid.to(input.dtype), interpolation_mode=0, padding_mode=0, align_corners=True
        )  # bilinear, zeros
    if (
        input.device.type == "mps"
        and input.shape[0] == grid.shape[0] > 1
        and input.numel() * input.element_size() > MPS_INPUT_BYTES
        and not torch.is_grad_enabled()
        and not (torch.compiler.is_compiling() or torch.compiler.is_exporting() or torch.jit.is_tracing())
    ):
        # One MPS call over an all-pairs correlation volume (RAFT at 1080p: 4 GiB) ran out of memory; blocks do not
        step = max(1, MPS_INPUT_BYTES // (input[0].numel() * input.element_size()))
        blocks = zip(input.split(step), grid.split(step), strict=True)
        return torch.cat(
            [F.grid_sample(x, g, mode=mode, padding_mode=padding_mode, align_corners=align_corners) for x, g in blocks]
        )
    return F.grid_sample(input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)


def keep_range(out: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Clamp a bilinear, zero-padded resample `out` of a float image `source` to `[min(source, 0), max(source, 0)]`.

    Bilinear weights sum to 1, so the exact result stays in that range; float rounding moves it by an ulp (an image
    in [0, 1] warps to 1.0000001, which the models' input check rejects). No host sync (tensor bounds).
    """
    if not out.is_floating_point():
        return out
    lo = source.detach().amin().clamp(max=0).to(out.dtype)
    hi = source.detach().amax().clamp(min=0).to(out.dtype)
    return torch.minimum(torch.maximum(out, lo), hi)
