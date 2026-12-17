"""Device memory checks for eager paths that trade speed for memory only when the fast one would not fit."""

from __future__ import annotations

import torch

from fastforks._core.tracing import EXPORTING_FOR_MLX, in_onnx_export


def _capturing() -> bool:
    return (
        torch.compiler.is_compiling()
        or torch.compiler.is_exporting()
        or torch.jit.is_tracing()
        or in_onnx_export()
        or EXPORTING_FOR_MLX.get()
    )


def fits_free_memory(nbytes: int, device: torch.device) -> bool:
    """Whether `nbytes` more fit on `device`: CUDA's free memory (less 10 %) plus the allocator's cached free blocks.

    Other devices, and while compiling, tracing or exporting: always (the traced graph keeps the unchunked ops;
    other devices chunk by their own rules).
    """
    if device.type != "cuda" or _capturing():
        return True
    free, _ = torch.cuda.mem_get_info(device)
    return nbytes <= int(free * 0.9) + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def window_chunks(
    windows: int, per_image: int, per_window: int, device: torch.device, chunk_bytes: int = 512 << 20
) -> list[tuple[int, int, int]] | None:
    """Window attention in chunks when the scores of all `windows` (`per_window` bytes each) won't fit.

    Returns `(start, end, first)` slices that never cross an image (`per_image` windows each), `first` being the
    chunk's first window within its image (the shifted-window mask's row); None when the whole batch fits, the batch
    is one chunk anyway, or the call is compiled, traced or not on CUDA.
    """
    if device.type != "cuda" or _capturing():
        return None
    step = max(1, chunk_bytes // per_window)
    if windows <= step or fits_free_memory(windows * per_window, device):
        return None
    out, start = [], 0
    while start < windows:
        end = min(start + step, (start // per_image + 1) * per_image)
        out.append((start, end, start % per_image))
        start = end
    return out
