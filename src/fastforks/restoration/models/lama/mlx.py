"""LaMa on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks._core.preprocess import Crop, pad_widths
from fastforks.restoration._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.restoration._runner import Context


def _real(ctx: Context) -> object:
    from . import model  # noqa: PLC0415 - imports torch: a miss only

    return model._network(ctx)  # noqa: SLF001


def _blank(params: Params) -> object:
    from . import model  # noqa: PLC0415 - imports torch: a miss only

    return model._skeleton(params)  # noqa: SLF001


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`), the masking and paste-back in NumPy."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    mask = "required"
    Params = Params

    # the buffer cache the network's temporaries reuse (held while this runner lives)
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 256}

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def pad(self, x: np.ndarray) -> tuple[np.ndarray, Crop]:  # ty: ignore[invalid-method-override] - an array runner
        """Symmetric padding at the bottom / right to a multiple of 8 (upstream `pad_img_to_modulo`)."""
        h, w = x.shape[-2:]
        left, right, top, bottom = pad_widths(h, w, self.ctx.io)
        if bottom or right:
            x = np.pad(x, ((0, 0), (0, 0), (0, bottom), (0, right)), mode="symmetric")
        return x, Crop(top, left, h, w)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The inpainted batch (RGB + mask channels in, RGB out)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        img, mask = image[:, :3], image[:, 3:]
        inp = np.concatenate([img * (1 - mask), mask], 1).transpose(0, 2, 3, 1)
        pred = self.mlx(mx.array(np.ascontiguousarray(inp)).astype(getattr(mx, self.ctx.dtype))).astype(mx.float32)
        mx.eval(pred)
        return {"image": mask * np.array(pred).transpose(0, 3, 1, 2) + (1 - mask) * img}


RUNNERS = {"portable_mlx": MlxPortable}
