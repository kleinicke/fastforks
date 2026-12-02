"""The adapted timm ViT on Apple MLX, NumPy in and out (`libnet.mlx_runner`): imports no torch on a warm cache."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks.shared.libnet import mlx_runner

if TYPE_CHECKING:
    from fastforks._core.runner import Context


class Mlx(mlx_runner.Mlx):
    """Apple MLX: the same adapted network as `model.py`, written out in MLX (`libnet.mlx_vit_cls`)."""

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The timm ViT with the checkpoint's weights (CPU, eval)."""
        from .model import network  # noqa: PLC0415 - torch

        return network(ctx)

    def sources(self) -> tuple[Path, ...]:
        """The checkpoint conversion shapes the cached arrays."""
        return (Path(__file__).with_name("model.py"),)


RUNNERS = {"portable_mlx": Mlx}
