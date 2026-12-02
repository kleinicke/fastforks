"""Inception-v3 on Apple MLX, NumPy in and out (`libnet.mlx_runner`); torch only to convert on a cache miss."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks.shared.libnet import mlx_runner

if TYPE_CHECKING:
    from fastforks.classification._runner import Context


class Mlx(mlx_runner.Mlx):
    """The adapted torchvision network (`transform_input`, no aux head), written in MLX (`libnet.mlx_inception`)."""

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """As `model._network` (a conversion cache miss only: imports torch)."""
        from .model import _network  # noqa: PLC0415 - imports torch

        return _network(self, ctx)  # ty: ignore[invalid-argument-type] - the MLX runner stands in for the torch one


RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}
