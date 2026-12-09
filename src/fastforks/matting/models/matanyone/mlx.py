"""MatAnyone on Apple MLX without PyTorch: the network, the memory bank and `process_video`'s loop are `mlx_net`'s.

NumPy frames and the NumPy mask go in, the alpha comes out as NumPy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks.matting._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from fastforks.matting._runner import Context


class MlxPortable(Runner):
    """Apple MLX: the network, the memory bank and `process_video`'s loop in MLX operations (`mlx_net`), no PyTorch."""

    arrays = "numpy"
    Params = Params
    mask = "required"
    video = True
    dtypes = ("float32", "float16")
    module = Runner.module  # the MLX network is not exportable
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        path = ctx.weights()[0]
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxMatAnyone(sd, ctx.dtype),
            real=ctx.state_dict,
            skeleton=lambda: mlx_port.header_skeleton(path),
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def _alphas(self, frames: Callable[[int], np.ndarray], n: int, mask: np.ndarray) -> Iterator[Any]:
        """The matte `[H, W]` (MLX, evaluated) of each of `n` frames; `frames(t)` is `[1, 3, H, W]` RGB in `[0, 1]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        return self.mlx.alphas(
            lambda t: mx.array(np.asarray(frames(t), np.float32)).transpose(0, 2, 3, 1),
            n,
            mx.array(np.asarray(mask, np.float32)),
            warmup=p.warmup,
            dilate=p.dilate,
            erode=p.erode,
        )

    def __call__(  # ty: ignore[invalid-method-override] - NumPy, not torch (an array runner)
        self, image: np.ndarray, trimap: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Alpha `[B, H, W]` of each image as a one-frame video, `trimap` = the mask `[B, 1, H, W]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        assert trimap is not None  # noqa: S101 - mask = "required": the core passes it
        out = [next(iter(self._alphas(lambda _t, x=x: x[None], 1, m[0]))) for x, m in zip(image, trimap, strict=True)]
        return {"alpha": np.array(mx.stack(out).astype(mx.float32))}

    def track(  # ty: ignore[invalid-method-override] - NumPy, not torch (an array runner)
        self, frames: Callable[[int], np.ndarray], n_frames: int, size: tuple[int, int], mask: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Alpha `[T, H, W]` float32, each frame copied out as it is done."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = np.empty((n_frames, *size), np.float32)
        for t, alpha in enumerate(self._alphas(frames, n_frames, mask)):
            out[t] = np.array(alpha.astype(mx.float32))
        return {"alpha": out}


RUNNERS = {"portable_mlx": MlxPortable}
