"""FlexGlue on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

ALIKED's keypoint network (`shared.aliked.mlx`), the ConvNeXt descriptor and the transformer with its match head
(`mlx_net`) are built by one `mlx_port.recorded`: the first load converts the checkpoints into the conversion cache
and freezes ALIKED's structure, every later load reads both back. `describe` queues the ConvNeXt on the squashed
image and ALIKED's maps, then reads the keypoints on the host (the features stay on MLX); `match` runs the nine
layers, the head and the mutual nearest neighbours.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.matching._runner import Runner

from .params import STRIDE, Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context


def _networks(ctx: Context, *, weights: bool) -> SimpleNamespace:
    """The torch ALIKED-n16 and FlexGlue's split state dicts (torch: a conversion-cache miss, or the fallback)."""
    from .model import Matcher, split_checkpoint  # noqa: PLC0415

    extractor = Matcher(ctx.params, dense=False).extractor
    if weights:
        extractor.load_state_dict(ctx.state_dict(1), strict=True)
        glue = split_checkpoint(ctx.state_dict(0))
    else:
        glue = split_checkpoint(ctx.state_dict(0))  # the memory-mapped checkpoint (shapes only)
    extractor.eval().requires_grad_(requires_grad=False)
    return SimpleNamespace(aliked=extractor, glue=glue)


class MlxPortable(Runner):
    """ALIKED keypoints, the descriptor, the transformer and the match head in MLX operations."""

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

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def make(net: Any) -> tuple[Any, Any]:  # noqa: ANN401 - a torch network or its skeleton
            return aliked_mlx.MlxAliked(net.aliked), mlx_net.MlxFlexGlue(net.glue, getattr(mx, ctx.dtype))

        self._aliked, self._glue = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            make,
            real=lambda: _networks(ctx, weights=True),
            skeleton=lambda: _networks(ctx, weights=False),
            sources=(*mlx_net.SOURCES, Path(aliked_mlx.__file__)),
        )

    def describe(self, image: np.ndarray) -> tuple[np.ndarray, Any]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """Keypoints `[N, 2]` (input pixels, corner origin) and the descriptor's `[1, h, w, 256]` MLX features."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.kernels.graph_mlx.ops import bilinear_nhwc  # noqa: PLC0415 - imports mlx
        from fastforks.shared.lightglue.mlx import resize_long  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        x = mx.array(np.asarray(image, np.float32))
        h, w = x.shape[-2:]
        small = resize_long(x, p.long_side) if p.long_side > 0 else x
        scale = np.array([small.shape[-1] / w, small.shape[-2] / h], np.float32)
        maps = self._aliked.maps(small)  # queued: the ConvNeXt runs while the host reads the keypoints
        sq = bilinear_nhwc(x.transpose(0, 2, 3, 1), (p.size, p.size), (h / p.size, w / p.size), align=False)
        features = self._glue.descriptor(sq)
        mx.async_eval(features)
        kpts, _ = self._aliked(maps)
        return (kpts.astype(np.float32) + np.float32(0.5)) / scale, features

    def match(self, image1: np.ndarray, image2: np.ndarray, described: tuple[Any, Any]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """`__call__` with the two images' `describe` results."""
        (k0, f0), (k1, f1) = described
        p = self.ctx.params
        sizes = [np.array([im.shape[-1], im.shape[-2]], np.float32) for im in (image1, image2)]
        cf = self._glue.decode(f0, f1)
        pairs, scores = self._glue.match(
            cf, [f.shape[1:3] for f in (f0, f1)], (k0, k1), sizes, p.threshold, p.max_distance_px, STRIDE
        )
        return {"keypoints1": k0 - 0.5, "keypoints2": k1 - 0.5, "pairs": pairs, "scores": scores}

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        return self.match(image1, image2, (self.describe(image1), self.describe(image2)))


RUNNERS = {"portable_mlx": MlxPortable}
