"""LoFTR on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks.matching._runner import Runner

from .params import DIVISOR, Params, resized_size

if TYPE_CHECKING:
    from fastforks.matching._runner import Context


class MlxPortable(Runner):
    """The whole matcher written in MLX operations (`mlx_net`), fine matching included."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def build() -> tuple[dict, dict]:
            sd = ctx.state_arrays(0, key="state_dict", strip="matcher.")
            return mlx_net.prepare(sd), {}

        found = convert_cached(ctx, mlx_net.LAYOUT, build, dtype="float32", sources=mlx_net.SOURCES)
        self.net = mlx_net.MlxLoFTR(found.arrays, ctx.params, ctx.dtype)

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The matched points of both images, their index pairs and confidences."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        for image in (image1, image2):
            h, w = image.shape[-2:]
            rh, rw = resized_size(h, w, self.ctx.params.long_side)
            if min(rh, rw) < DIVISOR * 2:
                msg = f"image of {w} x {h} px is too small for LoFTR (matched at {rw} x {rh}; at least 16 px per side)"
                raise InputError(msg)
        k1, k2, scores = self.net(mx.array(image1), mx.array(image2))
        idx = np.arange(len(scores))
        return {"keypoints1": k1, "keypoints2": k2, "pairs": np.stack([idx, idx], -1), "scores": scores}


RUNNERS = {"portable_mlx": MlxPortable}
