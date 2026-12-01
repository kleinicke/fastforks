"""CodeFormer on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks._core.errors import InputError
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
    """Apple MLX: the network written in MLX operations (`mlx_net`), the aligned crop check as portable."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    KERNELS = False
    # held while this runner lives. 512 x 512 at 0 / 512 / 1024 MB (ms): kernels float16 291 / 216 / 196,
    # float32 458 / 413 / 375
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 512}

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        kernels = self.KERNELS and ctx.dtype == "float16"  # float32 runs as portable (as the graph port's kernels)
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype, ctx.params.fidelity, kernels=kernels),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def pad(self, x: np.ndarray) -> tuple[np.ndarray, Crop]:  # ty: ignore[invalid-method-override] - an array runner
        """No padding: the network takes exactly the aligned `size` x `size` face crop."""
        h, w = x.shape[-2:]
        n = self.ctx.params.size
        if (h, w) != (n, n):
            msg = f"CodeFormer restores an aligned {n} x {n} face crop, got {h} x {w} (resize or align the face first)"
            raise InputError(msg)
        return x, Crop(0, 0, h, w)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The restored batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx(mx.array(image)).astype(mx.float32)
        mx.eval(out)
        return {"image": np.array(out)}


class MlxKernels(MlxPortable):
    """Apple MLX, float16: the convs through `conv_mlx`'s Winograd kernel."""

    KERNELS = True


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxKernels}
