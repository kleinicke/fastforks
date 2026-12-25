"""RTMPose / RTMW / DWPose on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the crops (`shared.topdown.mlx_crop`: mmpose's affine crop as one Metal
kernel) stay on the GPU through the normalisation and the network, the SimCC decoding and the mapping back to the image
run in NumPy; the network is `mlx_net` read from the conversion cache (`mlx_port.recorded`: the first load of a
variant converts the checkpoint, which imports torch). `model.py` keeps the torch runners.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.pose._runner import HostTopDown
from fastforks.shared.topdown import FLIP, MEAN, STD
from fastforks.shared.topdown import host as topdown

from .params import SPLIT, Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

_LAYOUT = "rtmpose-v1"  # the conversion cache's layout tag of `mlx_net` (bump with its arrays)


def decode(sx: np.ndarray, sy: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """(crop coordinates `[P, K, 2]` x, y in network input pixels, scores `[P, K]`) of float32 SimCC logits."""
    ix, iy = sx.argmax(-1), sy.argmax(-1)
    vx, vy = sx.max(-1), sy.max(-1)
    return np.stack([ix, iy], -1).astype(np.float32) / SPLIT, np.minimum(vx, vy) * np.float32(scale)


class MlxPortable(HostTopDown):
    """Apple MLX: the network written in MLX operations (float32 or float16 trunk, float32 SimCC head)."""

    uint8_input = True  # the crops read the 8-bit levels: uint8 images need no float32 copy
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415

        a: Params = ctx.params
        self.mlx = mlx_port.recorded(
            ctx,
            _LAYOUT,
            lambda net: mlx_net.MlxRTMPose(net, ctx.dtype),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=(Path(mlx_net.__file__), Path(__file__).with_name("net.py"), Path(__file__).with_name("model.py")),
        )
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        self.mean, self.std = mx.array(MEAN, mx.float32), mx.array(STD, mx.float32)  # per channel (NHWC)
        self.flip = np.array(FLIP[ctx.variant.output_info["label_set"]])
        self.net_size = np.array([a.width, a.height], np.float32)

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded (BatchNorm folded): float32, CPU."""
        from fastforks.shared.cspnext import fold_bn  # noqa: PLC0415 - torch

        from .model import extra  # noqa: PLC0415
        from .net import RTMPose  # noqa: PLC0415

        net = RTMPose(ctx.params)
        net.load_state_dict(fold_bn(ctx.state_dict(key="state_dict", strip="", extra=extra())))
        return net.eval()

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same network without weights."""
        from .net import RTMPose  # noqa: PLC0415 - torch

        return RTMPose(ctx.params).eval()

    def logits(self, crops: mx.array) -> tuple[np.ndarray, np.ndarray]:
        """float32 SimCC logits (x `[P, K, 2 w]`, y `[P, K, 2 h]`) of crops `[P, h, w, 3]` in 0..255."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        x = (crops - self.mean) / self.std
        p = x.shape[0]
        flip = self.ctx.params.flip_test
        if flip:
            x = mx.concatenate([x, x[:, :, ::-1]])
        mx_x, mx_y = self.mlx(x)
        mx.eval(mx_x, mx_y)
        sx, sy = np.array(mx_x, copy=False).astype(np.float32), np.array(mx_y, copy=False).astype(np.float32)
        if not flip:
            return sx, sy
        fx = sx[p:][:, self.flip][..., ::-1]
        fy = sy[p:][:, self.flip]
        return (sx[:p] + fx) * 0.5, (sy[:p] + fy) * 0.5

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Crop centres and sizes of the person boxes."""
        return topdown.crop_boxes(boxes, self.ctx.params.height, self.ctx.params.width)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> mx.array:
        """Crops `[P, h, w, 3]` in 0..255 at the network size, on the GPU (evaluated with the network)."""
        return topdown.crop_lazy(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def join(self, crops: list[mx.array]) -> mx.array:
        """The crops of several images as one batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        return mx.concatenate(crops)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: mx.array, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """SimCC decoding, mapped back to the input."""
        coords, score = decode(*self.logits(crops), self.ctx.params.score_scale)
        kp = coords * (size / self.net_size)[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp.astype(np.float32), "keypoint_scores": score, "scores": score.mean(1)}


RUNNERS = {"portable_mlx": MlxPortable}
