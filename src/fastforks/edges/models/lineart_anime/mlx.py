"""Anime line art on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fastforks.edges._runner import Runner

from .params import PAD, Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.edges._runner import Context


class MlxPortable(Runner):
    """The U-Net written in MLX operations (`mlx_net`); one image per call, the resizes on MLX too."""

    arrays = "numpy"
    batch = 1  # as before batching: not measured on Apple GPUs
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._unet()  # noqa: SLF001

        def real() -> object:
            net = skeleton()
            net.load_state_dict(ctx.state_dict())  # ty: ignore[unresolved-attribute]
            return net.eval()  # ty: ignore[unresolved-attribute]

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx

        request_cache(self, 128)  # e2e 1080x1920: as fast as 256 / 512, leaner

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Line map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.edges import _mlx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        x = _mlx.to_detect(mx.array(image), self.ctx.params.short_side)
        h, w = x.shape[2:]
        hn, wn = PAD * math.ceil(h / PAD), PAD * math.ceil(w / PAD)
        if (hn, wn) != (h, w):  # OpenCV's uint8 `INTER_CUBIC`: rounded levels
            x = mx.clip(mx.round(mm.resize_cubic(x, (hn, wn))), 0, 255)
        y = self.mlx(((x / 127.5 - 1).transpose(0, 2, 3, 1)).astype(getattr(mx, self.ctx.dtype)))
        y = y[..., 0].astype(mx.float32) * 127.5 + 127.5  # [B, hn, wn]
        if (hn, wn) != (h, w):  # float `INTER_CUBIC`
            y = mm.resize_cubic(y[:, None], (h, w))[:, 0]
        out = _mlx.to_input(1 - mx.clip(y, 0, 255) / 255, image.shape[2:]).astype(mx.float32)
        mx.eval(out)
        return {"edges": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable}
