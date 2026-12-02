"""MonSter++ on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.stereo._mlx import MlxStereo, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX operations (`shared.mlx_monster`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 512

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion caches (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_monster, mlx_port  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._net(twin_context(ctx))  # noqa: SLF001

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._skeleton(ctx)  # noqa: SLF001

        def state() -> object:

            return twin_context(ctx).state_dict(key="state_dict")

        dino = converted(
            ctx,
            mlx_monster.DINO_LAYOUT,
            lambda: mlx_monster.prepare_dino(state()),  # ty: ignore[invalid-argument-type]
            dtype=ctx.dtype,
            fp32=mlx_monster.fp32,
        )
        return mlx_port.recorded(
            ctx,
            mlx_monster.LAYOUT,
            lambda net: mlx_monster.MlxMonster(net, ctx.dtype, ctx.params.iters, dino),
            real=real,
            skeleton=skeleton,
            sources=mlx_monster.SOURCES,
        )


RUNNERS = {"portable_mlx": MlxPortable}
