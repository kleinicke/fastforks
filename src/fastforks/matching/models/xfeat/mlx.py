"""XFeat on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The dense network (`mlx_net`), keypoint selection and nearest neighbours (`mlx_post`) and the shared `MlxLightGlue`.
Only each image's score map and the matcher's index decisions are read on the host. The results equal the portable
runner's up to float32 rounding; keypoints of equal score may be ranked differently (upstream's sort is not stable
either).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.matching._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

LAYOUT = "xfeat-mlx-v1"


class MlxPortable(Runner):
    """The extractor, matcher and keypoint steps in MLX operations."""

    arrays = "numpy"
    dtypes = ("float32",)
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX networks from the conversion cache (the checkpoints, and torch, only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.lightglue import mlx as glue_mlx  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params

        def make(net: Any) -> tuple[Any, Any]:  # noqa: ANN401 - a torch module or its skeleton
            glue = None if net.matcher is None else glue_mlx.MlxLightGlue(net.matcher)
            return mlx_net.MlxDense(net.xfeat.net, p.detection_threshold), glue

        def real() -> Any:  # noqa: ANN401 - torch: a miss only
            from .model import load_matcher  # noqa: PLC0415

            return load_matcher(ctx, "cpu")

        def skeleton() -> Any:  # noqa: ANN401 - torch: a cache file without a stored structure
            from .model import Matcher  # noqa: PLC0415

            return Matcher(p)

        self._dense, self._glue = mlx_port.recorded(
            ctx,
            f"{LAYOUT}-{p.matcher}",
            make,
            real=real,
            skeleton=skeleton,
            sources=(Path(mlx_net.__file__), Path(glue_mlx.__file__)),
        )

    def _dense_maps(self, image: np.ndarray) -> tuple[Any, Any, np.ndarray]:
        """Queue an image's descriptors and score map; with the detection image's `(width, height)`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.lightglue.mlx import resize_long  # noqa: PLC0415 - imports mlx

        long_side = self.ctx.params.long_side
        x = mx.array(image)
        if long_side > 0:
            x = resize_long(x, long_side)
        feats, score = self._dense(x)
        mx.async_eval(feats, score)
        return feats, score, np.array([x.shape[-1], x.shape[-2]])

    def _keypoints(self, feats: Any, score: Any, size: np.ndarray) -> tuple[np.ndarray, Any]:  # noqa: ANN401 - MLX arrays
        """Keypoints (float32 `(x, y)` in the detection image) and their MLX descriptors."""
        from . import mlx_post  # noqa: PLC0415 - imports mlx

        kpts, desc = mlx_post.detect(feats, score, self.ctx.params.max_keypoints)
        w, h = size.tolist()
        scale = np.array([w / (w // 32 * 32), h / (h // 32 * 32)], np.float32)  # upstream `rw1`, `rh1`
        return kpts.astype(np.float32) * scale, desc

    @staticmethod
    def _to_input(kpts: np.ndarray, size: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Keypoints of the resized image in input pixels (pixel centres at integers, as LightGlue's `extract`)."""
        h, w = image.shape[-2:]
        if (int(size[0]), int(size[1])) == (w, h):
            return kpts
        scale = np.array([size[0] / w, size[1] / h], np.float32)
        return (kpts + 0.5) / scale - 0.5

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        from . import mlx_post  # noqa: PLC0415 - imports mlx

        # both networks are queued first: the second runs while the host ranks the first image's keypoints
        (f1, m1, s1), (f2, m2, s2) = self._dense_maps(image1), self._dense_maps(image2)
        (k1, d1), (k2, d2) = self._keypoints(f1, m1, s1), self._keypoints(f2, m2, s2)
        if self._glue is None:
            pairs, scores = mlx_post.mutual_nearest(d1, d2)
        else:
            pairs, scores = self._glue((k1, d1, s1), (k2, d2, s2))
        return {
            "keypoints1": self._to_input(k1, s1, image1),
            "keypoints2": self._to_input(k2, s2, image2),
            "pairs": pairs,
            "scores": scores,
        }


RUNNERS = {"portable_mlx": MlxPortable}
