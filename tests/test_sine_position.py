"""Check packed coordinates against the independent, per-axis position formulas."""

from __future__ import annotations

import math

import pytest
import torch

from fastforks.promptable_segmentation.models.sam3.net import sam3
from fastforks.shared.sine_position import detr_position, sine_features


def _reference(axis: torch.Tensor, width: int = 128, temperature: float = 10000.0) -> torch.Tensor:
    steps = torch.arange(width, device=axis.device).to(axis.dtype)
    phase = axis[..., None] / (temperature ** (2 * (steps // 2) / width))
    return torch.stack((phase[..., ::2].sin(), phase[..., 1::2].cos()), dim=-1).flatten(-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("queries", [0, 1, 200])
def test_box_order_and_precision(dtype: torch.dtype, queries: int) -> None:
    boxes = torch.randn(2, 4, queries, generator=torch.Generator().manual_seed(7)).transpose(1, 2).to(dtype)
    cx, cy, w, h = (boxes * (2 * math.pi)).unbind(-1)
    expected = torch.cat([_reference(axis) for axis in (cy, cx, w, h)], dim=-1)
    torch.testing.assert_close(sam3.encode_boxes(boxes), expected, rtol=0, atol=0)


@pytest.mark.parametrize(("h", "w"), [(1, 1), (7, 3), (25, 42), (72, 72)])
def test_grid_normalization_and_axis_order(h: int, w: int) -> None:
    y = torch.arange(1, h + 1, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(1, w + 1, dtype=torch.float32)[None, :].expand(h, w)
    scale = 2 * math.pi
    rows = _reference(y / (y[-1:, :] + 1e-6) * scale)
    cols = _reference(x / (x[:, -1:] + 1e-6) * scale)
    sam = torch.cat((rows, cols), dim=-1).permute(2, 0, 1)[None]
    torch.testing.assert_close(sam3.grid_position_encoding(h, w), sam, rtol=0, atol=0)

    rows = _reference(y / (h + 1e-6) * scale, 32, 500.0)
    cols = _reference(x / (w + 1e-6) * scale, 32, 500.0)
    detr = torch.cat((rows, cols), dim=-1).reshape(1, h * w, 64)
    torch.testing.assert_close(detr_position(h, w, 64, torch.device("cpu"), 500.0), detr, rtol=0, atol=0)


@pytest.mark.parametrize("width", [-2, 0, 3])
def test_invalid_width(width: int) -> None:
    with pytest.raises(ValueError, match="positive and even"):
        sine_features(torch.ones(1), width)
