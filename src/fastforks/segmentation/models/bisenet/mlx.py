"""BiSeNet face parsing on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_CLASSES = 19  # fixed: the CelebAMask-HQ classes of the checkpoint


class MlxPortable(Runner):
    """The main head in MLX operations (`mlx_net`); `kernels`: the translator's conv kernels."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX head from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def skeleton() -> object:
            from .net import BiSeNet  # noqa: PLC0415 - imports torch: a miss only

            return BiSeNet(num_class=_CLASSES)

        def real() -> object:
            from .model import network  # noqa: PLC0415 - imports torch: a miss only

            return network(ctx)

        kernels = ctx.mode == "kernels"
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,  # the same arrays in both modes
            lambda n: mlx_net.network(n, ctx.dtype, kernels=kernels),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def _logits(self, image: np.ndarray) -> mx.array:
        """The network's float32 logits `[B, 512, 512, 19]` on MLX, image by image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        size = target_size(*image.shape[-2:], self.ctx.params.resize)
        x = mm.normalise(mm.resize_aa(mx.array(image), size), self.ctx.io).transpose(0, 2, 3, 1)
        return mx.concatenate([self.mlx(x[i : i + 1]) for i in range(x.shape[0])]).astype(mx.float32)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 19, H, W]` of a batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        out = mlx_seg.resize(self._logits(image), image.shape[-2:])
        return {"logits": np.ascontiguousarray(np.array(out).transpose(0, 3, 1, 2))}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the logits stay on MLX up to the resize-and-argmax kernel."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.resize_argmax_np(self._logits(image), image.shape[-2:])


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
