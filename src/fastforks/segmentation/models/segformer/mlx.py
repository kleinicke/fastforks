"""SegFormer on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_MIN_SIDE = 29  # smallest network input side (see `model._MIN_SIDE`)


class MlxPortable(Runner):
    """The folded network in `mlx.core` operations (`mlx_net`); both modes (the depthwise Metal kernel is shared)."""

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
            import torch  # noqa: PLC0415 - a miss only

            from fastforks.shared.seginfer import pretrained  # noqa: PLC0415

            from .model import _Net  # noqa: PLC0415

            return _Net(pretrained(ctx), torch.float32, kernels=False)

        def skeleton() -> object:
            import torch  # noqa: PLC0415

            from fastforks.shared.seginfer import transformers  # noqa: PLC0415 - imports torch: a miss only

            from .model import _Net  # noqa: PLC0415

            cls = getattr(transformers(), ctx.params.arch)
            cfg = cls.config_class.from_json_file(str(ctx.weights()[0]))
            return _Net(cls(cfg).eval(), torch.float32, kernels=False)

        dtype = run_dtype(ctx)
        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda n: mlx_net.MlxSegFormer(n, dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def _input(self, image: np.ndarray) -> tuple[mx.array, tuple[tuple[int, int], ...]]:
        """The normalised input `[B, 3, h, w]` and the logits' resize steps (to the input size, then the image)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        size = target_size(h, w, self.ctx.params.resize)
        size = (max(size[0], _MIN_SIDE), max(size[1], _MIN_SIDE))  # very thin images (aspect > 70): stretched
        fixed = self.ctx.params.resize[0] == "fixed"  # HF processor: PIL resize, logits straight to the image size
        steps = ((h, w),) if fixed else (size, (h, w))
        x = mx.array(image)
        x = mm.resize_aa(x, size) if fixed else mm.resize(x, size)
        return mm.normalise(x, self.ctx.io), steps

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, classes, H, W]` of a batch."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        x, steps = self._input(image)
        return {"logits": mlx_seg.steps_scores_np(self.net(x), steps)}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]`: the logits stay on MLX up to the resize-and-argmax kernel (no CPU copy of the scores)."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        x, steps = self._input(image)
        return mlx_seg.steps_argmax_np(self.net(x), steps)


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
