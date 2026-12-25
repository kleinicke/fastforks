"""C-FoundationStereo on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from fastforks.stereo._mlx import MlxStereo, layout_tag, twin_context

from .params import Params, iters, max_disp

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


class _MlxFs(MlxStereo):
    """C-FoundationStereo-S in MLX operations (`mlx_net`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 1024

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        prm: Params = ctx.params

        def state() -> dict[str, Any]:
            from .net.fast_foundation_stereo.ckpt_utils import tao_edgenext_keys  # noqa: PLC0415 - imports torch: a miss only

            return tao_edgenext_keys(twin_context(ctx).state_dict(key="state_dict", strip="model."))

        p = converted(
            ctx,
            layout_tag(mlx_net.LAYOUT, ctx),
            lambda: mlx_net.prepare(state(), max_disp(prm)),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        return mlx_net.Engine(p, prm.encoder, iters(prm), max_disp(prm), ctx.dtype)


class _MlxFfs(MlxStereo):
    """The distilled "ffs" nets in MLX operations (`mlx_ffs`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 256

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx

        from . import mlx_ffs  # noqa: PLC0415 - imports mlx

        prm: Params = ctx.params

        def state() -> dict[str, Any]:
            from .model import _ffs_extra  # noqa: PLC0415 - imports torch: a miss only
            from .net.fast_foundation_stereo.ckpt_utils import remap_state_dict  # noqa: PLC0415 - imports torch: a miss only

            return remap_state_dict(twin_context(ctx).state_dict(strip="", extra=_ffs_extra()))

        p = converted(
            ctx,
            layout_tag(mlx_ffs.LAYOUT, ctx),
            lambda: mlx_ffs.prepare(state(), max_disp(prm)),
            dtype=ctx.dtype,
            fp32=mlx_ffs.fp32,
        )
        return mlx_ffs.Engine(p, iters(prm), max_disp(prm), ctx.dtype)


class MlxRunner(MlxStereo):
    """Apple MLX, hand-written: C-FoundationStereo-S (`mlx_net`) and the distilled "ffs" nets (`mlx_ffs`)."""

    Params = Params

    def __new__(cls, ctx: Context) -> MlxStereo:  # noqa: D102
        return cast("MlxStereo", {"fs": _MlxFs, "ffs": _MlxFfs}[ctx.params.arch](ctx))


RUNNERS = {"portable_mlx": MlxRunner}
