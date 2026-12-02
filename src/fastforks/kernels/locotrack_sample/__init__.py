"""LocoTrack's 7 x 7 local sampling directly into correlation operand layout, and its fused initial estimate."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "sample_float": "pppiiiiillllll",
    "sample_half": "pppiiiiillllll",
    "sample_half_xy32": "pppiiiiillllll",
    "initial_heat": "pppppii",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def neighborhood(grid: torch.Tensor, points: torch.Tensor, *, round_xy: bool = True) -> torch.Tensor:
    """Sample NHWC frame grids at 256-raster (x, y) track coordinates.

    `round_xy=False` keeps float32 coordinates on a float16 grid (`grid_sample` rounds them to the grid dtype).
    """
    b, t, h, w, c = grid.shape
    n = points.shape[1]
    if points.shape != (b, n, t, 2) or points.dtype != torch.float32 or grid.device != points.device:
        msg = "Expected float32 (B, N, T, 2) coordinates on the feature grid device"
        raise ValueError(msg)
    name = {torch.float32: "sample_float", torch.float16: "sample_half" if round_xy else "sample_half_xy32"}.get(
        grid.dtype
    )
    if name is None:
        msg = "Expected a float32 or float16 feature grid"
        raise ValueError(msg)
    out = grid.new_empty((b, n, t, 49, c), dtype=torch.float16)
    if out.numel():
        load(grid.device).launch(
            name,
            (7, min(b * n * t, 65535), 1),
            (32, 8, 1),
            grid,
            points.contiguous(),
            out,
            t,
            h,
            w,
            c,
            n,
            *grid.stride(),
            b * n * t,
        )
    return out


def initial_heat(
    cost_hi: torch.Tensor, cost_lo: torch.Tensor, weight: torch.Tensor, t: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Points `[B * N, T, 2]` (256 raster) and the occlusion head's statistics `[T * B * N, 6]` of fp16 cost maps.

    `cost_hi` `[T * B * N, 64, 64]` and `cost_lo` `[T * B * N, 32, 32]` in `(t, b, n)` order; `weight` holds the
    float32 3 x 3 conv weights `[2, 3, 3]` followed by its bias (19 values).
    """
    maps = cost_hi.shape[0]
    if (
        cost_hi.shape[1:] != (64, 64)
        or cost_lo.shape != (maps, 32, 32)
        or cost_hi.dtype != torch.float16
        or cost_lo.dtype != torch.float16
        or weight.shape != (19,)
        or weight.dtype != torch.float32
        or maps % t
    ):
        msg = "Expected fp16 [M, 64, 64] / [M, 32, 32] cost maps, M divisible by T, and 19 float32 conv values"
        raise ValueError(msg)
    points = cost_hi.new_empty((maps // t, t, 2), dtype=torch.float32)
    stats = cost_hi.new_empty((maps, 6), dtype=torch.float32)
    if maps:
        load(cost_hi.device).launch(
            "initial_heat",
            (maps, 1, 1),
            (256, 1, 1),
            cost_hi.contiguous(),
            cost_lo.contiguous(),
            weight,
            points,
            stats,
            t,
            maps // t,
        )
    return points, stats
