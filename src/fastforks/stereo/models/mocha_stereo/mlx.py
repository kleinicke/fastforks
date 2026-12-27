"""MoCha-Stereo on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.stereo._mlx import MlxStereo, layout_tag, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX operations (`mlx_net`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 128

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params

        def real() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._net(twin_context(ctx))  # noqa: SLF001

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._skeleton(ctx)  # noqa: SLF001

        return mlx_port.recorded(
            ctx,
            layout_tag(mlx_net.LAYOUT, ctx),
            lambda net: mlx_net.MlxMocha(net, ctx.dtype, p.iters, p.mccv),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )


RUNNERS = {"portable_mlx": MlxPortable}
