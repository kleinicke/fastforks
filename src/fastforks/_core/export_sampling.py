"""Portable sampling operators used by ONNX export graphs."""

from __future__ import annotations

import torch


def export_bilinear(value: torch.Tensor, grid: torch.Tensor, *, align_corners: bool = False) -> torch.Tensor:
    """Zero-padded bilinear sampling expressed as gathers for ONNX."""
    batch, channels, height, width = value.shape
    gh, gw = grid.shape[1:3]
    if align_corners:
        x = (grid[..., 0] + 1) / 2 * (width - 1)
        y = (grid[..., 1] + 1) / 2 * (height - 1)
    else:
        x = (grid[..., 0] + 1) * (width / 2) - 0.5
        y = (grid[..., 1] + 1) * (height / 2) - 0.5
    x0, y0 = x.floor(), y.floor()
    dx, dy = x - x0, y - y0
    if align_corners:
        # The RAFT and MemFlow update loops unroll dozens of these lookups. Gather the four
        # corners at once, sharing the horizontal and vertical bounds checks across neighbors.
        return _gather_window(value, x0, y0, dx, dy)
    flat = value.flatten(2)

    def corner(xi: torch.Tensor, yi: torch.Tensor) -> torch.Tensor:
        mask = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        xi = torch.where(xi < 0, torch.zeros_like(xi), xi)
        yi = torch.where(yi < 0, torch.zeros_like(yi), yi)
        xi = torch.where(xi >= width, torch.full_like(xi, width - 1), xi)
        yi = torch.where(yi >= height, torch.full_like(yi, height - 1), yi)
        idx = yi.long() * width + xi.long()
        idx = idx.reshape(batch, 1, gh * gw).expand(batch, channels, gh * gw)
        return flat.gather(2, idx).reshape(batch, channels, gh, gw) * mask.unsqueeze(1)

    return (
        corner(x0, y0) * ((1 - dx) * (1 - dy)).unsqueeze(1)
        + corner(x0 + 1, y0) * (dx * (1 - dy)).unsqueeze(1)
        + corner(x0, y0 + 1) * ((1 - dx) * dy).unsqueeze(1)
        + corner(x0 + 1, y0 + 1) * (dx * dy).unsqueeze(1)
    )


def _gather_window(
    value: torch.Tensor, x0: torch.Tensor, y0: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor
) -> torch.Tensor:
    batch, channels, height, width = value.shape
    gh, gw = x0.shape[1:]

    def neighbors(lower: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        upper = lower + 1
        lo_ok = (lower >= 0) & (lower < size)
        hi_ok = (upper >= 0) & (upper < size)
        return torch.where(lo_ok, lower, 0.0).long(), torch.where(hi_ok, upper, 0.0).long(), lo_ok, hi_ok

    left, right, l_ok, r_ok = neighbors(x0, width)
    top, bottom, t_ok, b_ok = neighbors(y0, height)
    top, bottom = top * width, bottom * width
    indices = torch.stack((top + left, top + right, bottom + left, bottom + right), dim=1)
    indices = indices.reshape(batch, 1, 4 * gh * gw).expand(-1, channels, -1)
    corners = value.flatten(2).gather(2, indices)
    tl, tr, bl, br = corners.view(batch, channels, 4, gh, gw).unbind(dim=2)
    return (
        tl * ((1 - dx) * (1 - dy) * (l_ok & t_ok))[:, None]
        + tr * (dx * (1 - dy) * (r_ok & t_ok))[:, None]
        + bl * ((1 - dx) * dy * (l_ok & b_ok))[:, None]
        + br * (dx * dy * (r_ok & b_ok))[:, None]
    )
