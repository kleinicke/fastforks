"""Interleaved sine and cosine features for box prompts and rectangular feature maps."""

from __future__ import annotations

import math
from typing import Any

import torch

from fastforks._core.patch import base_type
from fastforks._core.tracing import in_onnx_export


def sine_features(coords: torch.Tensor, width: int, temperature: float = 10000.0) -> torch.Tensor:
    """Append an even feature dimension, sharing each phase between its sine and cosine."""
    if width <= 0 or width % 2:
        msg = "Sine feature width must be positive and even"
        raise ValueError(msg)
    steps = torch.arange(0, width, 2, dtype=coords.dtype, device=coords.device)
    phase = coords[..., None] / (temperature ** (steps / width))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def grid_features(y: torch.Tensor, x: torch.Tensor, width: int, temperature: float = 10000.0) -> torch.Tensor:
    """Encode the two 1D axes once each, then broadcast to a row-first [H, W, 2 * width] grid."""
    h, w = y.shape[0], x.shape[0]
    features = sine_features(torch.cat((y, x)), width, temperature)
    rows = features[:h, None, :].expand(h, w, width)
    cols = features[None, h:, :].expand(h, w, width)
    return torch.cat((rows, cols), dim=-1)


def detr_position(h: int, w: int, d: int, device: torch.device, temperature: float) -> torch.Tensor:
    """DETR's normalized positions without a padding mask, [1, H * W, D] float32."""
    scale = 2 * math.pi
    y = torch.arange(1, h + 1, dtype=torch.float32, device=device) / (h + 1e-6) * scale
    x = torch.arange(1, w + 1, dtype=torch.float32, device=device) / (w + 1e-6) * scale
    return grid_features(y, x, d // 2, temperature).reshape(1, h * w, d)


def window_grid(features: torch.Tensor, splits: int) -> torch.Tensor:
    """One float32 [C, H/splits, W/splits] position table shared by all UniMatch windows."""
    _, channels, height, width = features.shape
    if splits < 1 or height % splits or width % splits or channels % 4:
        msg = "Window splits must divide both spatial dimensions and the channel count must be divisible by four"
        raise ValueError(msg)

    def axis(size: int) -> torch.Tensor:
        coords = torch.arange(1, size + 1, dtype=torch.float32, device=features.device)
        return coords / (coords[-1:] + 1e-6) * (2 * math.pi)

    table = grid_features(axis(height // splits), axis(width // splits), channels // 2)
    return table.permute(2, 0, 1).contiguous()


def add_window_grid(features: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Add a repeated position table to BCHW features without splitting and reassembling the windows."""
    _, h, w = table.shape
    windows = features.unflatten(-2, (-1, h)).unflatten(-1, (-1, w))
    return (windows + table[:, None, :, None, :]).reshape_as(features).contiguous()


def eager_uv(x: torch.Tensor) -> bool:
    """Only reuse private head outputs during eager CUDA inference."""
    return (
        not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not in_onnx_export()
        and not torch.is_grad_enabled()
        and x.is_cuda
    )


def uv_table(x: torch.Tensor, aspect: float, ratio: float, *, coord_dtype: torch.dtype) -> torch.Tensor:
    """Pack VGGT-style horizontal and vertical positions into a (W + H) by (C / 2) table.

    The spans use the image aspect ratio even when the feature grid has a different shape.
    Keep the original precision at each step, including MegaFlow's float32 coordinates.
    """
    _, channels, height, width = x.shape
    if channels % 4:
        msg = "UV position channels must be divisible by four"
        raise ValueError(msg)
    diagonal = (aspect**2 + 1.0) ** 0.5
    rx = aspect / diagonal * (width - 1) / width
    ry = 1.0 / diagonal * (height - 1) / height
    u = torch.linspace(-rx, rx, width, device=x.device, dtype=coord_dtype)
    v = torch.linspace(-ry, ry, height, device=x.device, dtype=coord_dtype)
    steps = torch.arange(channels // 4, device=x.device, dtype=torch.float64)
    omega = 1.0 / 100 ** (steps / (channels // 4))
    phase = torch.cat((u, v)).double()[:, None] * omega
    table = torch.cat((phase.sin(), phase.cos()), dim=1).float()
    return (table * ratio).to(x.dtype)


def add_uv_table_(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Broadcast a packed UV table into a private BCHW projection or resize result."""
    _, channels, height, width = x.shape
    cols, rows = table.split((width, height))
    x[:, : channels // 2].add_(cols.t()[None, :, None, :])
    x[:, channels // 2 :].add_(rows.t()[None, :, :, None])
    return x


def add_uv_position_(x: torch.Tensor, aspect: float, ratio: float, *, coord_dtype: torch.dtype) -> torch.Tensor:
    """Apply uncached UV positions to an owned BCHW projection or resize result."""
    return add_uv_table_(x, uv_table(x, aspect, ratio, coord_dtype=coord_dtype))


def add_kept_uv_position_(  # noqa: PLR0913 - one table's key
    tables: dict[tuple[Any, ...], torch.Tensor],
    x: torch.Tensor,
    aspect: float,
    ratio: float,
    *,
    coord_dtype: torch.dtype,
    sizes: int = 8,
) -> torch.Tensor:
    """`add_uv_position_` with the tables of the last `sizes` maps in `tables` (a dozen short launches each)."""
    with torch.cuda.device(x.device):
        # A captured graph must own the table even after later sizes evict it.
        if torch.cuda.is_current_stream_capturing():
            return add_uv_position_(x, aspect, ratio, coord_dtype=coord_dtype)
        stream = torch.cuda.current_stream().cuda_stream
    key = (*x.shape[1:], aspect, ratio, x.dtype, x.device, stream)
    if key not in tables:
        if len(tables) >= sizes:
            del tables[next(iter(tables))]
        tables[key] = uv_table(x, aspect, ratio, coord_dtype=coord_dtype)
    return add_uv_table_(x, tables[key])


def dpt_position(self: torch.nn.Module, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:  # noqa: N803 - upstream names
    """Override the VGGT and AnySplat heads' position step while retaining the original export path."""
    if eager_uv(x):
        tables = self.__dict__.setdefault("_uv_tables", {})
        return add_kept_uv_position_(tables, x, W / H, ratio, coord_dtype=x.dtype)
    return base_type(self)._apply_pos_embed(self, x, W, H, ratio)  # noqa: SLF001
