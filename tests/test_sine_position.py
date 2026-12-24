"""Check packed coordinates against the independent, per-axis position formulas."""

from __future__ import annotations

import math

import pytest
import torch

from fastforks.multiview.models.vggt.net.heads.utils import create_uv_grid, position_grid_to_embed
from fastforks.promptable_segmentation.models.sam3.net import sam3
from fastforks.shared.sine_position import add_kept_uv_position_, add_uv_position_, detr_position, sine_features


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


@pytest.mark.parametrize(("h", "w", "splits"), [(3, 5, 1), (12, 14, 2), (36, 24, 4), (32, 32, 8)])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_unimatch_grid_matches_split_and_merge(h: int, w: int, splits: int, layout: torch.memory_format) -> None:
    from fastforks.flow.models.gmflow.net.utils import feature_add_position  # noqa: PLC0415
    from fastforks.shared.sine_position import add_window_grid, window_grid  # noqa: PLC0415

    x = torch.randn(4, 128, h, w, generator=torch.Generator().manual_seed(7)).contiguous(memory_format=layout)
    original = x.clone()
    left, right = x.chunk(2)
    a, b = feature_add_position(left, right, splits, 128)
    table = window_grid(left, splits)
    assert table.shape == (128, h // splits, w // splits)
    torch.testing.assert_close(add_window_grid(x, table), torch.cat((a, b)), rtol=0, atol=0)
    assert torch.equal(x, original)


@pytest.mark.parametrize(("channels", "splits"), [(6, 2), (8, 0), (8, 3)])
def test_invalid_window_grid(channels: int, splits: int) -> None:
    from fastforks.shared.sine_position import window_grid  # noqa: PLC0415

    with pytest.raises(ValueError, match="Window splits"):
        window_grid(torch.zeros(2, channels, 4, 6), splits)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("coord_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(("h", "w"), [(1, 5), (11, 1), (23, 37)])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_uv_positions_match_dense_head(
    device: str, coord_dtype: torch.dtype, h: int, w: int, layout: torch.memory_format
) -> None:
    aspect, ratio = 518 / 392, 0.13
    dtype = torch.float16 if device == "cuda" else torch.float32
    x = torch.randn(2, 64, h, w, dtype=dtype, device=device).contiguous(memory_format=layout)
    grid = create_uv_grid(w, h, aspect_ratio=aspect, dtype=coord_dtype, device=x.device)
    table = (position_grid_to_embed(grid, x.shape[1]) * ratio).to(x.dtype)
    expected = x + table.permute(2, 0, 1)[None]
    actual = add_uv_position_(x, aspect, ratio, coord_dtype=coord_dtype)
    assert actual is x
    assert actual.is_contiguous(memory_format=layout)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
def test_kept_uv_positions_match_and_are_bounded() -> None:
    tables: dict = {}
    for w in (*range(3, 9), 3, 8):
        x = torch.randn(2, 64, 5, w, dtype=torch.float16, device="cuda")
        expected = add_uv_position_(x.clone(), 1.5, 0.1, coord_dtype=torch.float32)
        actual = add_kept_uv_position_(tables, x, 1.5, 0.1, coord_dtype=torch.float32, sizes=4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(tables) <= 4
