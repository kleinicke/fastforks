"""FastViT on Apple MLX, NumPy in and out (`libnet.mlx_runner`); torch only to convert on a cache miss."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks.shared.libnet import mlx_runner

if TYPE_CHECKING:
    from fastforks.classification._runner import Context


class Mlx(mlx_runner.Mlx):
    """The re-parameterized network (RepMixer / MobileOne branches folded), written in MLX (`libnet.mlx_fastvit`)."""

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The timm network with its branches folded (a conversion cache miss only)."""
        from fastforks._optimize.fold import reparam  # noqa: PLC0415 - imports torch

        net = super().network(ctx)
        reparam(net)
        return net


RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}
