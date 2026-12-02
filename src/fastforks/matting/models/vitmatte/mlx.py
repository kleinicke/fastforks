"""ViTMatte on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.matting._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.matting._runner import Context

_PAD = 32  # fixed: the processor's `size_divisibility`


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`), the padding and the crop on MLX too."""

    arrays = "numpy"
    batch = 1
    Params = Params
    trimap: ClassVar = "required"
    dtypes = ("float32", "float16")
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._cpu_net(ctx)  # noqa: SLF001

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
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx

            request_cache(self, mb)

    def __call__(self, image: np.ndarray, trimap: np.ndarray | None) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB and its `[B, 1, H, W]` trimap in `[0, 1]`."""
        if trimap is None:  # trimap = "required": the task checks it before
            msg = "ViTMatte needs a trimap"
            raise RuntimeError(msg)
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        # `pixel_values` on the GPU: normalise, the trimap as the 4th channel, zero padding bottom-right; crop back
        h, w = image.shape[-2:]
        x = mx.concatenate([mm.normalise(mx.array(image), self.ctx.io), mx.array(trimap)], axis=1)
        x = mx.pad(x.transpose(0, 2, 3, 1), [(0, 0), (0, -h % _PAD), (0, -w % _PAD), (0, 0)])
        alpha = mx.concatenate([self.mlx(x[i : i + 1])[:, :h, :w, 0] for i in range(x.shape[0])]).astype(mx.float32)
        mx.eval(alpha)
        return {"alpha": np.array(alpha)}


RUNNERS = {"portable_mlx": MlxPortable}
