"""The mmseg CNN classics on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.segmentation._runner import Context


class MlxPortable(Runner):
    """The folded network in `mlx.core` operations (`mlx_net`); `kernels_mlx` adds the Winograd and direct kernels."""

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
            from .model import fold_batchnorms, network  # noqa: PLC0415 - imports torch: a miss only

            net = network(ctx)
            fold_batchnorms(net)
            return net

        def skeleton() -> object:
            from . import net as mm  # noqa: PLC0415 - imports torch
            from .model import fold_batchnorms  # noqa: PLC0415

            net = mm.build(ctx.params.arch)
            fold_batchnorms(net)
            return net

        dtype, kernels = run_dtype(ctx), ctx.mode == "kernels"
        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda n: mlx_net.MlxMMSeg(n, dtype, kernels=kernels),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def _scores(self, image: np.ndarray) -> tuple[object, tuple[tuple[int, int], tuple[int, int]]]:
        """Low-resolution logits (NHWC) and their resize steps: to the network input size, then the image size."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        size = target_size(h, w, self.ctx.params.resize)
        x = mm.normalise(mm.resize(mx.array(image), size), self.ctx.io)
        return self.net(x).transpose(0, 2, 3, 1), (size, (h, w))

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 150, H, W]` of a batch."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return {"logits": mlx_seg.steps_scores_np(*self._scores(image))}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch (the logits stay on MLX up to the resize-and-argmax kernel)."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.steps_argmax_np(*self._scores(image))


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
