"""IS-Net on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.matting._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.matting._runner import Context


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`), the pre- and post-processing on MLX too."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    KERNELS = False
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._cpu_net(ctx, fold=False)  # noqa: SLF001

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model.ISNetDIS(3, 1)

        kernels = self.KERNELS and ctx.dtype == "float16"  # float32 runs as portable (as the graph port's kernels)
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda n: mlx_net.network(n, ctx.dtype, kernels=kernels),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx

            request_cache(self, mb)

    def __call__(self, image: np.ndarray, trimap: np.ndarray | None) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]` (see `_Matting.__call__`, on MLX)."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        x = mx.array(image)
        s, (h, w) = self.ctx.params.size, x.shape[2:]
        x = mm.normalise(mm.resize(x, (s, s)), self.ctx.io)  # rebound: the full-size upload is freed before the net
        y = self.mlx(x)
        alpha = mm.min_max(mm.resize(y, (h, w))[:, 0], (1, 2)).astype(mx.float32)
        mx.eval(alpha)
        return {"alpha": np.array(alpha)}


class MlxKernels(MlxPortable):
    """Float16: the 3 x 3 convs through `conv_mlx`'s Winograd kernel, the stem its direct conv."""

    KERNELS = True


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxKernels}
