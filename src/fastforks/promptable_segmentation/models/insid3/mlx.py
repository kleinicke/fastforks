"""INSID3 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The backbone's patch features (resize, normalisation, the `features` DINOv3 MLX engine, unit length) run in MLX
(`mlx_net`); the matching and the clustering on the host in NumPy (`match`: torch's CPU results bit for bit);
the mask upsampling in MLX (`shared.mlx_resize`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks._core.model import load_variant
from fastforks._core.preprocess import mean_std
from fastforks.features._api import TASK, FeaturesModel
from fastforks.promptable_segmentation._runner import Runner

from . import match
from .params import Params

if TYPE_CHECKING:
    from fastforks._core.cards import Dtype
    from fastforks.promptable_segmentation._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

MLX_CACHE_MB = 256  # fixed: MLX buffer cache the hand network asks for (warm embed, 512 px: fp32 128 MB +7%, 256 +2.7%)


class MlxPortable(Runner):
    """The networks in `mlx.core` operations, the matching in NumPy.

    The backbone is the `features` family's DINOv3 MLX engine (its own conversion cache entry); the positional
    projector comes from this family's cache entry (float32 in both run dtypes), so a warm load builds nothing: no
    float32 backbone, no SVD, no PyTorch.
    """

    arrays = "numpy"
    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    prompts = frozenset({"reference"})
    compiled_methods = ("embed",)

    def __init__(self, ctx: Context) -> None:
        """The features engine in the run dtype, the cached positional projector (a miss: float32 engine + SVD)."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, mx, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params
        self.size = (p.image_size, p.image_size)
        card, variant = registry.resolve(TASK, p.encoder)
        norm = mean_std(variant.io)
        if norm is None:
            msg = f"insid3: the MLX runner normalises with a mean / std, the backbone's card has {variant.io.input!r}"
            raise ValueError(msg)

        def backbone(dtype: Dtype) -> mlx_net.MlxInsid3:
            enc = load_variant(TASK, card, variant, FeaturesModel, mode="portable", device="mlx", dtype=dtype)
            return mlx_net.MlxInsid3(enc._runner.engine, self.size, norm, variant.io.interpolation)  # noqa: SLF001  # ty: ignore[unresolved-attribute] - the features MLX runner's

        self.mlx = backbone(ctx.dtype)

        def build() -> dict[str, Any]:
            net = self.mlx if ctx.dtype == "float32" else backbone("float32")
            return {"p_perp": mx.array(mlx_net.positional_projector(net, p.svd_components))}

        layout = f"{mlx_net.LAYOUT}-k{p.svd_components}-s{p.image_size}"
        arrays = converted(ctx, layout, build, dtype=ctx.dtype, fp32=("p_perp",))
        self.p_perp = np.array(arrays["p_perp"], dtype=np.float32)
        request_cache(self, MLX_CACHE_MB)

    def embed(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Unit last-layer patch features `[B, C, h, w]` at `image_size` x `image_size`."""
        return {"features": self.mlx.embed(image)}

    def segment_reference(  # ty: ignore[invalid-method-override] - an array runner
        self, target: np.ndarray, references: np.ndarray, masks: list[np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Target mask `[h, w]` bool at the patch grid and each patch's similarity (`match.segment_reference`)."""
        p = self.ctx.params
        return match.segment_reference(self.p_perp, target, references, masks, self.size, p.tau, p.merge_threshold)

    def predict(self, features: object, size: tuple[int, int], **prompts: object) -> dict[str, np.ndarray]:  # noqa: ARG002  # ty: ignore[invalid-method-override]
        """Not a point / box model.

        Raises:
            InputError: Always.
        """
        msg = "INSID3 takes reference images and masks"
        raise InputError(msg)

    def upsample(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Feature-resolution masks `[..., h, w]` (bool or float) -> bool at `size` (upstream: bilinear > 0.5)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        lead = pred_masks.shape[:-2]
        x = mx.array(np.ascontiguousarray(pred_masks, np.float32).reshape(-1, 1, *pred_masks.shape[-2:]))
        return (np.array(mlx_resize.bilinear(x, size)) > match.HALF).reshape(*lead, *size)

    def networks(self) -> tuple[()]:
        """No PyTorch network: every weight lives on MLX."""
        return ()


RUNNERS = {"portable_mlx": MlxPortable}
