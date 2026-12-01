"""EoMT on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import eomt_windows, target_size

from .params import Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context


class MlxPortable(Runner):
    """The folded network written in MLX operations (`mlx_net`), the windows and their merge in MLX.

    Built from the checkpoint's tensors (a dict of meta tensors of the safetensors header when a skeleton is needed),
    no transformers module.
    """

    arrays = "numpy"
    probabilities = True  # class softmax x mask sigmoid, summed over the queries
    batch = None
    dtypes = ("float32", "float16")
    Params = Params
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: PLC0415
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        paths = ctx.weights()
        config = json.loads(Path(paths[0]).read_text())
        s = float(ctx.params.res_scale)
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.network(sd, config, s, ctx.dtype),
            real=lambda: ctx.state_dict(1, strip=""),
            skeleton=lambda: mlx_port.header_skeleton(paths[1]),
            sources=mlx_net.SOURCES,
        )
        self._mean, self._std = mx.array(IMAGENET_MEAN, mx.float32), mx.array(IMAGENET_STD, mx.float32)
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def _scores(self, image: np.ndarray) -> mx.array:
        """float32 MLX scores `[1, rh, rw, 150]` of one image `[1, 3, H, W]` at the network input size."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        rh, rw = target_size(h, w, self.ctx.params.resize)
        x = mx.array(image, dtype=mx.float32)
        if (rh, rw) != (
            h,
            w,
        ):  # PIL's antialiased downscale (torch's `antialias`): the shrinking axis widens its filter
            x = mm.resize_aa(x, (rh, rw)) if rh < h or rw < w else mm.resize(x, (rh, rw))
        x = (x.transpose(0, 2, 3, 1) - self._mean) / self._std
        s = self.ctx.params.window
        wins = [(y, z) for y in eomt_windows(rh, s) for z in eomt_windows(rw, s)]
        out = mlx_net.scores(self.mlx, x, wins, s)
        mx.eval(out)
        return out

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Semantic logits `[B, 150, H, W]` float32 of a batch (the windows of one image per forward pass)."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        size = (tuple(image.shape[-2:]),)
        return {"logits": np.concatenate([mlx_seg.steps_scores_np(self._scores(im[None]), size) for im in image])}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the argmax of the scores resized to the image, in one kernel."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        size = (tuple(image.shape[-2:]),)
        return np.concatenate([mlx_seg.steps_argmax_np(self._scores(im[None]), size) for im in image])


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
