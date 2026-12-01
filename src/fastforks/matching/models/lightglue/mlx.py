"""LightGlue on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

DISK's U-Net (`mlx_net`) or ALIKED (`shared.aliked.mlx`) with the matcher (`shared.lightglue.mlx`) are built by one
`mlx_port.recorded`: the first load converts the checkpoints into the conversion cache (and freezes the structure the
builders read), every later load reads them back. `describe` queues an image's dense maps and reads its keypoints on
the host (the descriptors stay on MLX); `match` runs the matcher.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.matching._runner import Runner

from .params import DISK_NMS, Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

LAYOUT = {"disk": "lightglue-disk-mlx-2", "aliked": "lightglue-aliked-mlx-1"}


def _networks(ctx: Context, *, weights: bool) -> SimpleNamespace:
    """The torch LightGlue (and ALIKED), or DISK's state dict (torch: a conversion-cache miss, or the fallback)."""
    from .model import Matcher, extractor_state  # noqa: PLC0415

    net = Matcher(ctx.params, extractor=ctx.params.extractor == "aliked")
    if weights:
        net.matcher.load_weights(ctx.state_dict(0), f"{ctx.variant.ref} checkpoint")
    net.matcher.eval().requires_grad_(requires_grad=False)
    if ctx.params.extractor == "disk":
        return SimpleNamespace(glue=net.matcher, extractor=extractor_state(ctx))  # the memory-mapped checkpoint
    if weights:
        net.extractor.load_state_dict(ctx.state_dict(1), strict=True)
    net.extractor.eval().requires_grad_(requires_grad=False)
    return SimpleNamespace(glue=net.matcher, extractor=net.extractor)


class MlxPortable(Runner):
    """The extractor's dense maps, keypoint selection, descriptors and LightGlue in MLX operations."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    module = Runner.module  # the MLX networks are not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the MLX networks from the conversion cache (the first load converts the checkpoints)."""
        super().__init__(ctx)
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.aliked import mlx as aliked_mlx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.lightglue import mlx as glue_mlx  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        disk = ctx.params.extractor == "disk"

        def make(net: Any) -> tuple[Any, Any]:  # noqa: ANN401 - torch modules, state dicts or their skeletons
            glue = glue_mlx.MlxLightGlue(net.glue)
            if disk:
                return mlx_net.MlxDisk(net.extractor, getattr(mx, ctx.dtype)), glue
            return aliked_mlx.MlxAliked(net.extractor), glue

        self._extractor, self._glue = mlx_port.recorded(
            ctx,
            LAYOUT[ctx.params.extractor],
            make,
            real=lambda: _networks(ctx, weights=True),
            skeleton=lambda: _networks(ctx, weights=False),
            sources=(*mlx_net.SOURCES, Path(glue_mlx.__file__), Path(aliked_mlx.__file__), Path(__file__)),
        )

    def _maps(self, x: Any) -> Any:  # noqa: ANN401 - MLX arrays
        """Queue the dense maps of the detection image `x` `[1, 3, h, w]` on MLX."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        from . import mlx_net, mlx_post  # noqa: PLC0415 - imports mlx

        if self.ctx.params.extractor == "aliked":
            return self._extractor.maps(x)
        h, w = x.shape[-2:]
        image = x.transpose(0, 2, 3, 1)
        image = mx.pad(image, [(0, 0), (0, -h % mlx_net.PAD), (0, -w % mlx_net.PAD), (0, 0)])
        heat, last = self._extractor.maps(image)
        peak = mlx_post.peaks(heat[0, :h, :w, 0], DISK_NMS, self.ctx.params.detection_threshold)
        mx.async_eval(peak)
        return peak, last

    def _detect(self, maps: Any) -> tuple[np.ndarray, Any]:  # noqa: ANN401 - MLX arrays
        """Keypoints `[N, 2]` (`(x, y)` pixels of the detection image) and their MLX descriptors `[N, D]`."""
        if self.ctx.params.extractor == "aliked":
            return self._extractor(maps)
        from . import mlx_post  # noqa: PLC0415 - imports mlx

        peak, last = maps
        kpts = mlx_post.keypoints(peak, self.ctx.params.max_keypoints)
        return kpts, mlx_post.unit(self._extractor.describe(last, kpts[:, 1], kpts[:, 0]))

    def _queue(self, image: np.ndarray) -> tuple[Any, tuple[int, ...]]:
        """An image's queued maps, with the `(width, height)` of the input and of the detection image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.lightglue.mlx import resize_long  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        x = mx.array(np.asarray(image, np.float32))
        small = resize_long(x, p.long_side) if p.long_side > 0 else x
        return self._maps(small), (x.shape[-1], x.shape[-2], small.shape[-1], small.shape[-2])

    def _features(self, maps: Any, sizes: tuple[int, ...]) -> tuple[np.ndarray, Any, np.ndarray]:  # noqa: ANN401 - MLX
        """Keypoints in input pixels (`Matcher.extract`'s), their MLX descriptors and the input's `(width, height)`."""
        kpts, desc = self._detect(maps)
        w, h, dw, dh = sizes
        scale = np.array([dw / w, dh / h], np.float32)
        kpts = (kpts.astype(np.float32) + np.float32(0.5)) / scale - np.float32(0.5)
        return kpts, desc, np.array([w, h], np.float32)

    def _result(self, f1: Any, f2: Any) -> dict[str, np.ndarray]:  # noqa: ANN401 - `_features` results
        pairs, scores = self._glue(f1, f2)
        return {"keypoints1": f1[0], "keypoints2": f2[0], "pairs": pairs, "scores": scores}

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        if self.ctx.params.extractor == "disk":
            # the U-Net is all of an image's time: the first image's descriptors are gathered, and its maps
            # released, before the second U-Net runs
            from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

            f1 = self._features(*self._queue(image1))
            mx.eval(f1[1])
            return self._result(f1, self._features(*self._queue(image2)))
        q1, q2 = self._queue(image1), self._queue(image2)  # the second runs while the host selects the first's
        return self._result(self._features(*q1), self._features(*q2))

    def describe(self, image: np.ndarray) -> tuple[np.ndarray, Any, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The image's keypoints, MLX descriptors and `(width, height)`: the per-image stage."""
        return self._features(*self._queue(image))

    match_reads_images = False

    def match(self, image1: np.ndarray, image2: np.ndarray, described: tuple[Any, Any]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """`__call__` with the two images' `describe` results (the images are not read again)."""
        del image1, image2
        return self._result(*described)


RUNNERS = {"portable_mlx": MlxPortable}
