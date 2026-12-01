"""Docling DocumentFigureClassifier on Apple MLX, NumPy in and out (`libnet.mlx_runner`); torch only to convert."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks.shared.libnet import mlx_runner

if TYPE_CHECKING:
    from fastforks.classification._runner import Context


class Mlx(mlx_runner.Mlx):
    """The family's adapted network, written in MLX (`libnet.mlx_effnet`)."""

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """As `model.network` (a conversion cache miss only: imports torch)."""
        from .model import network  # noqa: PLC0415 - imports torch

        return network(ctx)


RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}
