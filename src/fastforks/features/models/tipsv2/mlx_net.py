"""TIPSv2 on Apple MLX: the DINOv2 transformer with one register token and a bilinear, antialiased position table."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.mlx import converted
from fastforks.shared.mlx_vit import DINO_FP32, DinoEngine, dinov2_params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

HEADS = {"vitb": 12, "vitl": 16}
LAYOUT = "v1"


def _build(ctx: Context) -> dict:
    from .model import _network  # noqa: PLC0415 - torch: only when the cache has no converted weights

    return dinov2_params(_network(ctx).state_dict(), 14)


class Engine(DinoEngine):
    """TIPSv2 features (upstream's position table: bilinear, antialiased, to the grid size)."""

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights."""
        params = converted(ctx, LAYOUT, lambda: _build(ctx), dtype=ctx.dtype, fp32=DINO_FP32)
        super().__init__(params, ctx.dtype, HEADS[ctx.params.arch], 0.0, antialias=True, mode="bilinear")
