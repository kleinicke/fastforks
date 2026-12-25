"""SegNeXt on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_DIVISOR = 32  # fixed: the configs' `test_cfg=dict(size_divisor=32)`


class MlxPortable(Runner):
    """The folded network in `mlx.core` operations (`mlx_net`); both modes (the Metal kernels are the network)."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_dtype import run_dtype  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from .model import network  # noqa: PLC0415 - imports torch: a miss only

            return network(ctx)

        def skeleton() -> object:
            from fastforks.shared.mscan import fold  # noqa: PLC0415 - imports torch

            from . import net as sn  # noqa: PLC0415 - imports torch

            model = sn.build(ctx.params.arch)
            fold(model)
            return model

        dtype = run_dtype(ctx)
        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda n: mlx_net.MlxSegNeXt(n, dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def _scores(self, image: np.ndarray) -> tuple[mx.array, tuple[tuple[int, int], ...]]:
        """Logits at 1/8 of the padded size and their remaining resize steps (padded size, image size).

        As `model.Portable._scores`: padding on the right / bottom is cut off after the first step.
        """
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        size = target_size(h, w, self.ctx.params.resize)
        x = mm.normalise(mm.resize(mx.array(image), size), self.ctx.io)
        pad = (-size[0] % _DIVISOR, -size[1] % _DIVISOR)
        if pad != (0, 0):
            x = mx.pad(x, [(0, 0), (0, 0), (0, pad[0]), (0, pad[1])])
        s = self.net(x).transpose(0, 2, 3, 1)  # NHWC: the resize kernels' layout
        padded = (size[0] + pad[0], size[1] + pad[1])
        if pad == (0, 0):
            return s, (padded, (h, w))
        return mlx_seg.resize(s, padded)[:, : size[0], : size[1]], ((h, w),)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 150, H, W]` of a batch."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return {"logits": mlx_seg.steps_scores_np(*self._scores(image))}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch (the logits stay on MLX up to the resize-and-argmax kernel)."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.steps_argmax_np(*self._scores(image))


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
