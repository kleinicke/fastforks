"""The base of the SAM v1 families' Apple MLX runners, NumPy in and out: imports no PyTorch from a warm cache.

`SamArrays` (`sam`, `sam_hq`, `mobile_sam`, `efficientvit_sam`) prepares the encoder input like upstream's
`ResizeLongestSide` / `SamResize` (PIL bilinear of the 8-bit levels, mean / std, zero padding; bit for bit
`fast.prepare` on the CPU, in NumPy or, when the image needs the resize, on the GPU), scales the prompts into the
encoder frame in NumPy float64 and runs them on MLX
(`fastforks.shared.mlx_sam_heads`). Nothing here imports mlx before a model is loaded on `"mlx"`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from fastforks._core.preprocess import mean_std
from fastforks.promptable_segmentation._runner import Runner

if TYPE_CHECKING:
    from fastforks._core.cards import Io
    from fastforks._core.mlx import mx
    from fastforks.promptable_segmentation._runner import Context

__all__ = ["MASK_RESIZE_PIXELS", "SamArrays", "encoder_input"]

MASK_RESIZE_PIXELS = 64 << 20  # as `_runner`'s: the mask pixels of one prompt group


@lru_cache(maxsize=16)
def _mask_taps(low: int, side: int, size: tuple[int, int]) -> tuple[Any, Any]:
    """`postprocess`'s two resize matrices as their taps (`mlx_resize.matrix_positive`), once per size."""
    from fastforks.shared.mlx_resize import matrix_taps  # noqa: PLC0415 - imports mlx
    from fastforks.shared.mlx_sam_heads import _resize_matrices  # noqa: PLC0415 - imports mlx

    a, b = _resize_matrices(low, side, size)
    return matrix_taps(np.array(a)), matrix_taps(np.array(b))


def encoder_input(image: np.ndarray, io: Io, long_side: int, *, keep_if_long: bool = False) -> np.ndarray:
    """`[1, 3, H, W]` uint8 levels or float32 RGB in `[0, 1]` -> normalised, zero-padded `[1, S, S, 3]` float32.

    The families' `fast.prepare(exact=True)` in NumPy: values rounded to 0..255, PIL `BILINEAR` of the longest side to
    `long_side` (`S`), `/ 255`, mean / std, padding at the bottom and right. `keep_if_long`: EfficientViT-SAM's
    `SamResize`, which resizes only if the longest side differs (the same sizes).
    """
    from fastforks.shared.mlx_sam_heads import preprocess_shape  # noqa: PLC0415 - imports mlx

    h, w = image.shape[-2:]
    nh, nw = preprocess_shape(h, w, long_side)
    levels = image[0] if image.dtype == np.uint8 else np.rint(image[0] * np.float32(255))
    resize = max(h, w) != long_side if keep_if_long else (nh, nw) != (h, w)
    if resize:
        hwc = np.ascontiguousarray(levels.transpose(1, 2, 0).astype(np.uint8))
        hwc = np.asarray(Image.fromarray(hwc).resize((nw, nh), Image.Resampling.BILINEAR))
    else:
        hwc = np.ascontiguousarray(levels.transpose(1, 2, 0))
    rh, rw = hwc.shape[:2]
    out = np.zeros((1, long_side, long_side, 3), np.float32)
    # whole rows `[H, W * 3]` in place: NumPy's loops over a last axis of 3 are twice as slow
    rows = out[0, :rh, :rw].reshape(rh, rw * 3)
    np.divide(hwc.reshape(rh, rw * 3), np.float32(255), out=rows, dtype=np.float32)
    if io.input == "0-255":
        rows *= np.float32(255)
    elif (norm := mean_std(io)) is not None:
        mean, std = (np.tile(np.asarray(v, np.float32), rw) for v in norm)
        rows -= mean
        rows /= std
    return out


class SamArrays(Runner):
    """`predict`, `upsample` and `binary_masks` on `mlx_prompts` / `mlx_decoder`, NumPy in and out.

    The family builds `mlx_prompts` and `mlx_decoder` and its `embed`, whose maps go through `twins` (the image
    embedding, and `sam_hq`'s HQ feature, come back out of it without a copy).
    """

    arrays = "numpy"
    uint8_input = True  # the resize is of the 8-bit levels: uint8 images need no float32 copy
    batch = 1
    dtypes = ("float32", "float16")
    mlx_prompts: Any  # `mlx_sam_heads.MlxPrompts`, or SAM 2's own (`sam2.mlx_heads`: a family that overrides `predict`)
    mlx_decoder: Any  # `mlx_sam_heads.MlxDecoder`, or SAM 2's own

    def __init__(self, ctx: Context) -> None:
        """The memory of the latest embeddings."""
        super().__init__(ctx)
        from fastforks.shared.mlx_sam_heads import Twins  # noqa: PLC0415 - imports mlx

        self.twins = Twins()

    def pixels(self, image: np.ndarray, long_side: int, *, keep_if_long: bool = False) -> mx.array:
        """`encoder_input` on MLX. An image that needs the resize is prepared on the GPU, bit for bit the same."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_pil import padded_lookup, pil_bilinear  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_sam_heads import preprocess_shape  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        if max(h, w) == long_side:
            return mx.array(encoder_input(image, self.ctx.io, long_side, keep_if_long=keep_if_long))
        x = mx.array(np.ascontiguousarray(image[0]))
        if image.dtype != np.uint8:
            x = mx.round(x * 255).astype(mx.uint8)
        x = pil_bilinear(x[None], preprocess_shape(h, w, long_side))[0]
        # the host's arithmetic of each level: `encoder_input` of a one-row image of all 256 of them
        ramp = np.broadcast_to(np.arange(256, dtype=np.uint8), (1, 3, 1, 256))
        table = mx.array(encoder_input(ramp, self.ctx.io, 256)[0, 0])
        return padded_lookup(x, table, long_side)

    def predict(  # noqa: PLR0913 - one argument per prompt kind  # ty: ignore[invalid-method-override]
        self,
        features: dict[str, np.ndarray],
        size: tuple[int, int],
        *,
        points: np.ndarray | None,
        labels: np.ndarray | None,
        boxes: np.ndarray | None,
        masks: np.ndarray | None,
        multimask: bool,
    ) -> dict[str, np.ndarray]:
        """Upstream `SamPredictor.predict_torch` (prompts scaled like `ResizeLongestSide.apply_coords`)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_sam_heads import preprocess_shape  # noqa: PLC0415 - imports mlx

        (h, w), s = size, self.ctx.params.image_size
        nh, nw = preprocess_shape(h, w, s)
        xy = np.array([nw / w, nh / h], dtype=np.float64)
        pts = None if points is None or labels is None else (points.astype(np.float64) * xy).astype(np.float32)
        lab = None if points is None or labels is None else np.asarray(labels)
        box = None
        if boxes is not None:
            box = (boxes.astype(np.float64).reshape(-1, 2, 2) * xy).astype(np.float32).reshape(-1, 4)
        sparse = self.mlx_prompts.sparse(pts, lab, box)
        p = sparse.shape[0] if sparse is not None else 1 if masks is None else masks.shape[0]  # upstream's batch
        dense = self.mlx_prompts.no_mask
        if masks is not None:
            dense = self.mlx_prompts.dense(mx.array(np.ascontiguousarray(masks.transpose(0, 2, 3, 1), np.float32)))
        embedding = self.twins.array(features["image_embeddings"])
        hq = features.get("hq_features")
        low, iou = self.mlx_decoder.predict(
            embedding,
            dense,
            None if sparse is None else mx.array(sparse),
            p,
            multimask=multimask,
            hq=None if hq is None else self.twins.array(hq),
        )
        mx.eval(low, iou)
        return {"pred_masks": np.array(low.astype(mx.float32)), "iou_scores": np.array(iou.astype(mx.float32))}

    def _resize(self, pred_masks: np.ndarray, size: tuple[int, int]) -> Any:  # noqa: ANN401 - an mx.array
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_sam_heads import postprocess  # noqa: PLC0415 - imports mlx

        return postprocess(mx.array(np.ascontiguousarray(pred_masks, np.float32)), size, self.ctx.params.image_size)

    def upsample(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Upstream `Sam.postprocess_masks` on MLX: one matrix product per axis."""
        return np.array(self._resize(pred_masks, size))

    def _foreground(self, pred_masks: np.ndarray, size: tuple[int, int]) -> Any:  # noqa: ANN401 - an mx.array
        """`_resize(...) > 0` (bool `[P, M, H, W]`) in one kernel: the float32 maps at `size` are never in memory."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_resize import matrix_positive  # noqa: PLC0415 - imports mlx

        x = mx.array(np.ascontiguousarray(pred_masks, np.float32))
        return matrix_positive(x, *_mask_taps(x.shape[-1], self.ctx.params.image_size, size))

    def binary_masks(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """The foreground masks `[P, M, H, W]`, a group of prompts at a time."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        group = max(1, MASK_RESIZE_PIXELS // max(1, pred_masks.shape[1] * size[0] * size[1]))
        out = []
        for start in range(0, len(pred_masks), group):
            m = self._foreground(pred_masks[start : start + group], size)
            mx.eval(m)
            out.append(np.array(m))
        return np.concatenate(out) if len(out) > 1 else out[0]

    def networks(self) -> tuple[()]:
        """No PyTorch network: every weight lives on MLX."""
        return ()
