"""LoMa on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

Detector, descriptor, keypoint sampling and matcher in MLX operations (`mlx_net`). The two image resizes are
antialiased bicubic matrices (`shared.mlx_resize`) on the GPU; the keypoints and descriptions stay on MLX between
`describe` and `match` within a call and only the match decisions are read on the host. The detector and descriptor
arrays are `shared.dedode.mlx.prepare`'s, the matcher's `mlx_port.recorded`'s: two conversion-cache entries.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.matching._runner import Runner

from .params import MEAN, STD, STRIDE, SUBPIXEL_TEMP, Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

LAYOUT = "loma-v1"


def _torch_matcher(ctx: Context) -> Any:  # noqa: ANN401 - torch: a conversion-cache miss only
    from .model import _build_matcher  # noqa: PLC0415

    return _build_matcher(ctx, assign=False)


class MlxPortable(Runner):
    """Apple MLX: the networks of `mlx_net`, converted once into the conversion cache."""

    arrays = "numpy"
    dtypes = ("float32", "float16", "bfloat16")
    Params = Params
    module = Runner.module  # the MLX networks are not exportable

    def __init__(self, ctx: Context) -> None:
        """The MLX networks from the conversion cache (the first load converts the checkpoint)."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached, mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.dedode import mlx as dm  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params

        def build() -> tuple[dict, dict]:
            net = _torch_matcher(ctx)
            wino = ctx.dtype == "float16"
            arrays, det = dm.prepare(net.detector, "det", wino=wino)
            _, desc = dm.prepare(net.descriptor, "desc", wino=wino, out=arrays)
            return arrays, {"det": det, "desc": desc}

        found = convert_cached(
            ctx, f"{LAYOUT}-nets-{p.descriptor}", build, dtype=ctx.dtype, fp32=dm.fp32_names, sources=dm.SOURCES
        )

        def skeleton() -> Any:  # noqa: ANN401 - torch: a cache file without a stored structure
            from .model import Matcher  # noqa: PLC0415

            return Matcher(p)

        matcher = mlx_port.recorded(
            ctx,
            f"{LAYOUT}-matcher-{p.dim}-{p.input_dim}-{p.heads}-{p.layers}",
            lambda net: mlx_net.MlxMatcher(net.matcher, ctx.dtype),
            real=lambda: _torch_matcher(ctx),
            skeleton=skeleton,
            sources=(Path(mlx_net.__file__), *dm.SOURCES),
        )
        self._mlx = mlx_net.MlxLoMa(
            dm.MlxDetector(found.arrays, found.config["det"], ctx.dtype),
            dm.MlxDescriptor(found.arrays, found.config["desc"], ctx.dtype),
            matcher,
        )
        self._mean = mx.array(np.asarray(MEAN, np.float32)).reshape(1, 1, 1, 3)
        self._std = mx.array(np.asarray(STD, np.float32)).reshape(1, 1, 1, 3)

    def _features(self, image: np.ndarray) -> tuple[Any, Any]:
        """Queue the keypoints (normalised) and descriptions of one `[1, 3, H, W]` image on MLX."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        x = mx.array(image).astype(mx.float32)
        h, w = x.shape[-2:]
        scale = p.long_side / max(h, w)
        size = (int(scale * h) // STRIDE * STRIDE, int(scale * w) // STRIDE * STRIDE)
        det = mx.clip(mlx_resize.antialias(x, size, "bicubic"), 0, 1).transpose(0, 2, 3, 1)
        kpts = self._mlx.keypoints((det - self._mean) / self._std, p.max_keypoints, SUBPIXEL_TEMP)
        mx.async_eval(kpts)
        resized = mx.clip(mlx_resize.antialias(x, (p.size, p.size), "bicubic"), 0, 1).transpose(0, 2, 3, 1)
        if p.normalize_descriptor:
            resized = (resized - self._mean) / self._std
        desc = self._mlx.descriptions(resized, kpts)
        mx.async_eval(desc)
        return kpts, desc

    @staticmethod
    def to_input(keypoints: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Normalised keypoints in input pixels (pixel centres at integers)."""
        h, w = image.shape[-2:]
        return ((keypoints + 1) / 2 * np.asarray([w, h], np.float32) - 0.5).astype(np.float32)

    def _result(self, image1: np.ndarray, image2: np.ndarray, f1: Any, f2: Any) -> dict[str, np.ndarray]:  # noqa: ANN401
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        m0, scores = self._mlx.match(f1[0], f2[0], f1[1], f2[1], self.ctx.params.threshold)
        mx.eval(m0, scores, f1[0], f2[0])
        m0, scores = np.array(m0).astype(np.int64), np.array(scores)
        idx = np.flatnonzero(m0 > -1)
        return {
            "keypoints1": self.to_input(np.array(f1[0]), image1),
            "keypoints2": self.to_input(np.array(f2[0]), image2),
            "pairs": np.stack([idx, m0[idx]], axis=-1),
            "scores": scores[idx],
        }

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        return self._result(image1, image2, self._features(image1), self._features(image2))

    def describe(self, image: np.ndarray) -> tuple[Any, Any]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """Keypoints (normalised) and descriptions of one image."""
        return self._features(image)

    def match(self, image1: np.ndarray, image2: np.ndarray, described: tuple[Any, Any]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """`__call__` with the two images' `describe` results."""
        return self._result(image1, image2, *described)


RUNNERS = {"portable_mlx": MlxPortable}
