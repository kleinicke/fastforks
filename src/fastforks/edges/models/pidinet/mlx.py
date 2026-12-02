"""PiDiNet on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.edges._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.edges._runner import Context


class MlxPortable(Runner):
    """The converted network in MLX operations (`mlx_net`); the resizes on MLX too."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load folds the checkpoint's pixel differences)."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = converted(
            ctx,
            mlx_net.LAYOUT,
            lambda: mlx_net.prepare(ctx.state_arrays(key="state_dict")),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        self.mlx = mlx_net.network(p, ctx.dtype)
        request_cache(self, 128)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Soft edge map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.edges import _mlx  # noqa: PLC0415 - imports mlx

        x = _mlx.to_detect(mx.array(image), self.ctx.params.short_side)  # levels, RGB: the network flips to BGR itself
        edge = self.mlx(x.transpose(0, 2, 3, 1))
        if self.ctx.params.apply_filter:
            edge = (edge > 0.5).astype(mx.float32)  # noqa: PLR2004 - upstream's threshold
        if self.ctx.params.safe:
            edge = _mlx.safe_step(edge)
        out = _mlx.to_input(edge, image.shape[2:]).astype(mx.float32)
        mx.eval(out)
        return {"edges": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
