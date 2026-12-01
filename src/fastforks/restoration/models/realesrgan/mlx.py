"""Real-ESRGAN on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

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
    """Apple MLX: the network written in MLX operations (`mlx_net`), the padding and crop as portable."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    KERNELS = False
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        kernels = self.KERNELS and ctx.dtype == "float16"  # float32 runs as portable (as the graph port's kernels)
        self.mlx = mlx_port.recorded(
            ctx,
            f"{mlx_net.LAYOUT}-{'kernels' if kernels else 'portable'}",
            lambda net: mlx_net.network(net, ctx.dtype, kernels=kernels),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        self.net = None
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def pad(self, x: np.ndarray) -> tuple[np.ndarray, Crop]:  # ty: ignore[invalid-method-override] - an array runner
        """x2 / x1: reflect padding at the bottom and right to multiples of 2 / 4 (`RealESRGANer.pre_process`)."""
        mod = {2: 2, 1: 4}.get(self.ctx.params.scale)
        return reflect_to_multiple(x, mod) if mod else (x, Crop(0, 0, *x.shape[-2:]))

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The restored batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx(mx.array(image)).astype(mx.float32)
        mx.eval(out)
        return {"image": np.array(out)}


class MlxKernels(MlxPortable):
    """Apple MLX, float16: the convs through `conv_mlx`'s Winograd kernel, activation and residual fused."""

    KERNELS = True
    # the kernels' Winograd transforms recycle large buffers (512 x 512 float16, the peak unchanged): x4plus
    # 3907 / 2326 / 2090 ms at a 128 / 512 / 1024 MB buffer cache, anime-6b 1431 / 784 / 742, x2plus 541 / 525 / 503
    CACHE_MB: ClassVar[dict[str, int]] = {
        "realesrgan-x2plus": 128,
        "realesrgan-x4plus": 1024,
        "realesrgan-x4plus-anime-6b": 512,
    }


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxKernels}
