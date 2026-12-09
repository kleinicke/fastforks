"""MapAnything on Apple MLX: `mlx_net` on NumPy arrays, in and out.

The steps around the network are `model.py`'s with torch's CPU arithmetic: the antialiased bicubic resize to the
network size and the maps back at the input size (bilinear, bit for bit, `shared.mlx_resize`; the mask nearest), the
intrinsics rescaled to the input pixels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import UnposedRunner, upsample

from .params import Params, network_size

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


def nearest(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`[V, h, w]` at `size`, as torch's `interpolate(mode="nearest")` picks the pixels (float32 step)."""
    rows, cols = (
        np.minimum(np.floor(np.arange(n, dtype=np.float32) * (np.float32(m) / np.float32(n))).astype(np.intp), m - 1)
        for m, n in zip(a.shape[-2:], size, strict=True)
    )
    return a[:, rows[:, None], cols]


class MlxPortable(UnposedRunner):
    """MapAnything written in MLX operations (`mlx_net`) from the checkpoint's tensors."""

    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        super().__init__(ctx, mlx_net, mlx_net.MlxMapAnything)

    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images."""
        return network_size(h, w, self.ctx.params.long_side)

    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
        """Network images -> depth, points, confidence, mask and cameras (metric, the first camera = world)."""
        out = self.mlx(x)
        mask = np.array(out["mask"]) > 0.5  # noqa: PLR2004 - 0 / 1
        k = np.array(out["intrinsics"])
        host = {"cam_to_world": np.array(out["cam_to_world"]), "metric_scale": np.array(out["metric_scale"])}
        if net_hw == image_hw:
            maps = {name: np.array(out[name]) for name in ("depth", "confidence", "world_points")}
            return maps | host | {"mask": mask, "intrinsics": k}
        (hn, wn), (h0, w0) = net_hw, image_hw
        sx, sy = w0 / wn, h0 / hn
        k[:, 0, 0] *= sx
        k[:, 1, 1] *= sy
        k[:, 0, 2] = (k[:, 0, 2] + 0.5) * sx - 0.5
        k[:, 1, 2] = (k[:, 1, 2] + 0.5) * sy - 0.5
        return host | {
            "depth": upsample(out["depth"][:, None], image_hw)[:, 0],
            "confidence": upsample(out["confidence"][:, None], image_hw)[:, 0],
            "world_points": upsample(out["world_points"].transpose(0, 3, 1, 2), image_hw, channels_last=True),
            "mask": nearest(mask, image_hw),
            "intrinsics": k,
        }


RUNNERS = {"portable_mlx": MlxPortable}
