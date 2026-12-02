"""BridgeDepth on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.stereo._mlx import MlxStereo, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX operations (`mlx_net`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 128

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion caches (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def twin() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model, twin_context(ctx)

        def dino_state() -> object:
            model, t = twin()  # ty: ignore[not-iterable]
            return model._state(t)  # noqa: SLF001

        def real() -> object:
            model, t = twin()  # ty: ignore[not-iterable]
            return model._net(t)  # noqa: SLF001

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._skeleton(ctx)  # noqa: SLF001

        dino = converted(
            ctx,
            mlx_net.DINO_LAYOUT,
            lambda: mlx_net.prepare_dino(dino_state()),  # ty: ignore[invalid-argument-type]
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxBridgeDepth(net, ctx.dtype, ctx.params.max_disp, dino),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )


RUNNERS = {"portable_mlx": MlxPortable}
