"""DINOv2 linear probes on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context


class MlxPortable(Runner):
    """Patch logits in MLX; the windows' resize and average and the image-size argmax are Metal kernels (`mlx_seg`)."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached backbone and head."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.net = mlx_net.MlxLinear(ctx)

    def _slide(self, image: np.ndarray) -> mx.array:
        """Scores `[B, h, w, 150]` (float32, MLX) at the network input size."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        h, w = image.shape[-2:]
        x = mm.normalise(mm.resize(mx.array(image), target_size(h, w, p.resize)), self.ctx.io)
        scores = mlx_seg.slide_scores(self.net.low, x, (p.crop, p.crop), (p.stride, p.stride))
        if scores is None:  # the shorter side is resized to the crop, so never
            msg = f"input {x.shape[-2:]} is smaller than the {p.crop} crop"
            raise ValueError(msg)
        return scores

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 150, H, W]` of a batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        s = mlx_seg.resize(self._slide(image), tuple(image.shape[-2:])).transpose(0, 3, 1, 2)
        mx.eval(s)
        return {"logits": np.ascontiguousarray(np.array(s))}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the scores stay on MLX up to the argmax."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.resize_argmax_np(self._slide(image), tuple(image.shape[-2:]))


RUNNERS = {"portable_mlx": MlxPortable}
