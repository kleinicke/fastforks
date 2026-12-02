"""DeDoDe v2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

As the portable runner: each image is resized to the `size` square (bicubic, antialiased, clamped to [0, 1]) and
normalised, the detector's logits give the keypoints (`shared.dedode.mlx.sample_keypoints`), the descriptor is sampled
at them, and the matches are the mutual maxima of the dual softmax of the descriptions. The VGG encoders, refiners and
the -G DINOv2 are `shared.dedode.mlx`, converted once into the conversion cache. Only the keypoints and the matcher's
index decisions are read on the host.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.matching._runner import Runner

from .params import INV_TEMP, MEAN, STD, Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

LAYOUT = "dedode-v1"
# buffer cache: as fast as 1024 MB on v2-g and v2-b fp16 (v2-b fp32 within ~3 %), ~640 MB less peak
CACHE_MB = 384  # fixed: measured


def _torch_matcher(ctx: Context) -> Any:  # noqa: ANN401 - torch: a conversion-cache miss only
    """The float32 networks with their weights on the CPU (no amp, no folds)."""
    from .model import Matcher  # noqa: PLC0415

    net = Matcher(ctx.params)
    net.detector.load_state_dict(ctx.state_dict(0), strict=True)
    net.descriptor.load_state_dict(ctx.state_dict(1), strict=True)
    if net.dinov2 is not None:
        net.dinov2.load_state_dict(ctx.state_dict(2), strict=True)
    return net.eval().requires_grad_(requires_grad=False)


class MlxPortable(Runner):
    """Apple MLX: the networks as `shared.dedode.mlx`, the keypoint sampling and matching in MLX operations."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    module = Runner.module  # the MLX networks are not exportable

    def __init__(self, ctx: Context) -> None:
        """The MLX networks from the conversion cache (the first load converts the checkpoints)."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached, mx, request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared.dedode import mlx as dm  # noqa: PLC0415 - imports mlx

        def build() -> tuple[dict, dict]:
            net = _torch_matcher(ctx)
            wino = ctx.dtype == "float16"
            arrays, det = dm.prepare(net.detector, "det", wino=wino)
            _, desc = dm.prepare(net.descriptor, "desc", wino=wino, out=arrays)
            return arrays, {"det": det, "desc": desc}

        found = convert_cached(ctx, LAYOUT, build, dtype=ctx.dtype, fp32=dm.fp32_names, sources=dm.SOURCES)
        self.detector = dm.MlxDetector(found.arrays, found.config["det"], ctx.dtype)
        self.descriptor = dm.MlxDescriptor(found.arrays, found.config["desc"], ctx.dtype)
        self._dm = dm
        self._mean = mx.array(np.asarray(MEAN, np.float32)).reshape(1, 1, 1, 3)
        self._std = mx.array(np.asarray(STD, np.float32)).reshape(1, 1, 1, 3)
        request_cache(self, CACHE_MB)

    def describe(self, image: np.ndarray) -> tuple[np.ndarray, Any]:  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        """Keypoints (normalised coordinates, NumPy) and descriptions (an MLX array) of one `[1, 3, H, W]` image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        s = self.ctx.params.size
        x = mx.clip(mlx_resize.antialias(mx.array(image), (s, s), "bicubic"), 0, 1).transpose(0, 2, 3, 1)
        x = (x - self._mean) / self._std
        keypoints, _ = self._dm.sample_keypoints(self.detector(x), self.ctx.params.max_keypoints)
        desc = self.descriptor(x, keypoints)
        mx.eval(keypoints, desc)
        return np.array(keypoints), desc

    @staticmethod
    def to_input(keypoints: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Normalised keypoints in input pixels (pixel centres at integers)."""
        h, w = image.shape[-2:]
        return ((keypoints + 1) / 2 * np.asarray([w, h], np.float32) - 0.5).astype(np.float32)

    def match(  # ty: ignore[invalid-method-override] - an array runner: NumPy where the base is torch-typed
        self, image1: np.ndarray, image2: np.ndarray, described: tuple[tuple[np.ndarray, Any], tuple[np.ndarray, Any]]
    ) -> dict[str, np.ndarray]:
        """The pair's matches from both images' `describe` results."""
        (k1, d1), (k2, d2) = described
        pairs, scores = self._dm.dual_softmax_match(d1, d2, INV_TEMP, self.ctx.params.threshold)
        return {
            "keypoints1": self.to_input(k1, image1),
            "keypoints2": self.to_input(k2, image2),
            "pairs": pairs,
            "scores": scores,
        }

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Keypoints of both images, the index pairs of their matches and the match probabilities."""
        return self.match(image1, image2, (self.describe(image1), self.describe(image2)))


RUNNERS = {"portable_mlx": MlxPortable}
