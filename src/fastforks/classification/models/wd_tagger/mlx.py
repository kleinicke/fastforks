"""WD Tagger v3 on Apple MLX, NumPy in and out (`libnet.mlx_runner`); torch only to convert on a cache miss."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks.shared.libnet import mlx_runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.classification._runner import Context


class Mlx(mlx_runner.Mlx):
    """The tagger network (ViT / EVA-02: `libnet.mlx_vit_cls`; ConvNeXt: `libnet.mlx_cnn`)."""

    Params = Params

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The tagger network with its first convolution taking RGB (a conversion cache miss only)."""
        from .model import network  # noqa: PLC0415 - imports torch

        return network(ctx)


RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}
