"""LoopMap on Apple MLX: `mlx_net` between the shared host steps of `multiview._mlx`; NumPy in and out."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import OptionsError
from fastforks.multiview._mlx import UnposedRunner, cameras, evaluated, invert, matmul32, upsample

from .params import Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


class MlxPortable(UnposedRunner):
    """LoopMap written in MLX operations (`mlx_net`) from the checkpoint's tensors.

    `offload` and `chunk_tokens` only schedule memory on a discrete GPU; they are accepted and ignored here (one unified
    memory, no change of the result).
    """

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        if ctx.params.long_side % 16:
            msg = "LoopMap long_side must be a multiple of 16"
            raise OptionsError(msg)
        super().__init__(ctx, mlx_net, mlx_net.MlxLoopMap)
        self.steps = 0  # the refinement passes the last call ran (the stopping rule's choice)

    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images: the long side scaled to `long_side`, each side a multiple of 16."""
        scale = self.ctx.params.long_side / max(h, w)
        return tuple(16 * max(1, math.floor(v * scale / 16 + 0.5)) for v in (h, w))  # ty: ignore[invalid-return-type]

    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
        """Network images -> depth and cameras in the frame of view 0 (the pose encoding is world-to-camera)."""
        p = self.ctx.params
        pred = self.mlx(x, p.max_steps, p.cutoff)
        self.steps = self.mlx.steps
        pose = np.array(evaluated(pred["pose_enc"]))
        w2c, k = cameras(pose, net_hw, image_hw)
        (hn, wn), (h0, w0) = net_hw, image_hw
        # the principal point goes through the half-pixel shift before the scaling (as the torch runner does)
        k[:, 0, 2] = (np.float32(wn / 2) + np.float32(0.5)) * np.float32(w0 / wn) - np.float32(0.5)
        k[:, 1, 2] = (np.float32(hn / 2) + np.float32(0.5)) * np.float32(h0 / hn) - np.float32(0.5)
        return {
            "depth": upsample(evaluated(pred["depth"]).transpose(0, 3, 1, 2), image_hw)[:, 0],
            "intrinsics": k,
            "cam_to_world": matmul32(w2c[:1], invert(w2c)),
        }


RUNNERS = {"portable_mlx": MlxPortable}
