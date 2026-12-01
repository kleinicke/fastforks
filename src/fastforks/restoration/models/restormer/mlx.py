"""Restormer on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.restoration._host import reflect_to_multiple
from fastforks.restoration._runner import Crop, Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.restoration._runner import Context


def _real(ctx: Context) -> object:
    from . import model  # noqa: PLC0415 - imports torch: a miss only

    return model._network(ctx)  # noqa: SLF001


def _blank(params: Params) -> object:
    from . import model  # noqa: PLC0415 - imports torch: a miss only

    return model._skeleton(params)  # noqa: SLF001


class MlxPortable(Runner):
    """Apple MLX: the upstream network written in `mlx.core` operations (`mlx_net`), the padding as `Portable`."""

    arrays = "numpy"
    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    # 134-268 MB activations at 512 x 512: at the default 128 MB buffer cache every one is a fresh zero-filled
    # allocation (M1 Pro, deblur fp16 warm: 1062 ms; 512 MB 858, 1024 MB 732, 2048 MB 699)
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 1024}

    def __init__(self, ctx: Context) -> None:
        """Build the network on MLX from the conversion cache (the checkpoint only on a miss); no PyTorch one kept."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxRestormer(net, ctx.dtype),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)  # held while this runner lives

    def pad(self, x: np.ndarray) -> tuple[np.ndarray, Crop]:  # ty: ignore[invalid-method-override] - an array runner
        """The test scripts: reflect-pad bottom / right to a multiple of 8."""
        return reflect_to_multiple(x, self.ctx.params.multiple)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The restored batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx(mx.array(image)).astype(mx.float32)
        mx.eval(out)
        return {"image": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable}
