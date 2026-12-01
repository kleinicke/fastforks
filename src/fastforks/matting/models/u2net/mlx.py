"""U²-Net on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.matting._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.matting._runner import Context


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`), the pre- and post-processing on MLX too."""

    arrays = "numpy"
    batch = 1
    dtypes = ("float32", "float16")
    Params = Params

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

            return model._skeleton(ctx.params)  # noqa: SLF001

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda n: mlx_net.network(n, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def __call__(self, image: np.ndarray, trimap: np.ndarray | None) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]` (see `_Matting.__call__`, on MLX)."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        x = mx.array(image)
        s, (h, w) = self.ctx.params.size, x.shape[2:]
        x = mm.resize_aa(x, (s, s))
        x = x / mx.maximum(x.max(axis=(1, 2, 3), keepdims=True), mm.TINY)
        y = mm.min_max(self.mlx(mm.normalise(x, self.ctx.io)), (1, 2, 3)).transpose(0, 3, 1, 2)
        alpha = mm.resize(y, (h, w))[:, 0].astype(mx.float32)
        mx.eval(alpha)
        return {"alpha": np.array(alpha)}


RUNNERS = {"portable_mlx": MlxPortable}
