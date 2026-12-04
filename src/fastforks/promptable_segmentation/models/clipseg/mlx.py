"""CLIPSeg on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The vision tower, text tower and decoder written in MLX (`mlx_net`). The processor's resize (torch's CPU antialiased
bilinear of the uint8 levels, `shared.mlx_pil.torch_u8_bilinear`, then mean / std) and the mask upsampling
(`shared.mlx_resize`) run on MLX, bit for bit the torch CPU ones. The text embeddings of the latest prompts are kept.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.preprocess import scale_host
from fastforks.promptable_segmentation._runner import Runner
from fastforks.shared.clip_tokenizer import ClipTokenizer

from .params import CONTEXT, SIZE, TEXT_CACHE, Params

if TYPE_CHECKING:
    from fastforks.promptable_segmentation._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

MLX_CACHE_MB = 128  # fixed: MLX's freed-buffer pool (calls repeat one fixed network size)


def _box(mask: np.ndarray) -> np.ndarray:
    """The bounding box `[x0, y0, x1, y1]` of a bool mask `[h, w]`, float32 normalised by its size (empty: zeros)."""
    h, w = mask.shape
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(ys):
        return np.zeros(4, np.float32)
    return np.array([xs[0], ys[0], xs[-1] + 1, ys[-1] + 1], np.float32) / np.array([w, h, w, h], np.float32)


class MlxPortable(Runner):
    """The networks in `mlx.core` operations; the weights come from the conversion cache (the checkpoint on a miss)."""

    arrays = "numpy"
    uint8_input = True  # the processor resizes the 8-bit levels: uint8 images need no float32 copy
    dtypes = ("float32", "float16")
    Params = Params
    prompts = frozenset({"text"})
    mask_size = (SIZE, SIZE)
    compiled_methods = ("embed", "decode")

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint), the tokenizer."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, mx, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.extract = mlx_net.EXTRACT
        p = converted(ctx, mlx_net.LAYOUT, lambda: mlx_net.prepare(ctx.state_dict(1)), weights=1, dtype=ctx.dtype)
        self.mlx = mlx_net.MlxClipSeg(p, ctx.dtype)
        request_cache(self, MLX_CACHE_MB)
        levels = np.broadcast_to(np.arange(256, dtype=np.float32) / np.float32(255), (1, 3, 1, 256))
        self._levels = mx.array(np.ascontiguousarray(scale_host(levels, ctx.io), np.float32).reshape(-1))
        paths = ctx.weights()
        self.tokenizer = ClipTokenizer(paths[2], paths[3], context=CONTEXT)
        self._text: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def condition(self, text: str) -> Any:  # noqa: ANN401 - an mx.array
        """The projected text embedding `[1, 512]` (compute dtype, MLX) of `text`, cached for the latest prompts."""
        with self._lock:
            hit = self._text.get(text)
            if hit is not None:
                self._text.move_to_end(text)
                return hit
        c = self.mlx.text(np.asarray(self.tokenizer(text)))
        with self._lock:
            c = self._text.setdefault(text, c)
            self._text.move_to_end(text)
            while len(self._text) > TEXT_CACHE:
                self._text.popitem(last=False)
        return c

    def pixels(self, image: np.ndarray) -> Any:  # noqa: ANN401 - an mx.array
        """`[1, 3, H, W]` uint8 levels or float32 in [0, 1] -> the normalised network input `[1, 3, 352, 352]` (MLX).

        As `model.Portable.pixels` on the CPU: levels rounded to uint8, torch's antialiased uint8 resize, `/ 255`,
        mean / std (`_levels`: that of each of the 256 levels per channel, so the resize stays on the GPU).
        """
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_pil import torch_u8_bilinear  # noqa: PLC0415 - imports mlx

        if image.dtype != np.uint8:
            image = np.clip(np.rint(image * np.float32(255)), 0, 255).astype(np.uint8)
        y = torch_u8_bilinear(mx.array(np.ascontiguousarray(image)), (SIZE, SIZE))
        x = mx.take(self._levels, y.astype(mx.int32) + mx.arange(0, 768, 256, dtype=mx.int32).reshape(1, 3, 1, 1))
        mx.eval(x)  # the resize's buffers are free before the network runs
        return x

    def embed(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The extracted vision activations `layer3`, `layer6`, `layer9` (float32)."""
        return self.mlx.embed(self.pixels(image))

    def predict(self, features: object, size: tuple[int, int], **prompts: object) -> dict[str, np.ndarray]:  # noqa: ARG002  # ty: ignore[invalid-method-override]
        """Not offered: CLIPSeg takes text prompts.

        Raises:
            InputError: Always.
        """
        msg = "CLIPSeg takes a text prompt (text=...)"
        raise InputError(msg)

    def segment_concept(  # ty: ignore[invalid-method-override] - an array runner
        self, features: dict[str, np.ndarray], text: str | None, boxes: object = None, labels: object = None
    ) -> dict[str, np.ndarray]:
        """One query: the mask of every pixel of `text` (`model.Portable.segment_concept` in NumPy).

        Raises:
            InputError: No text, or exemplar boxes.
        """
        del labels
        if text is None or boxes is not None:
            msg = "CLIPSeg takes a text prompt (text=...) only"
            raise InputError(msg)
        logits = self.mlx.segment(features, self.condition(text))[0]
        with np.errstate(over="ignore"):  # exp of a very negative logit: sigmoid 0
            score = np.float32(1) / (np.float32(1) + np.exp(-logits.max().reshape(1)))
        return {"scores": score, "boxes": _box(logits > 0)[None], "pred_masks": logits[None]}

    def upsample(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Bilinear to the input size (the inverse of the processor's square resize)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        return np.array(mlx_resize.bilinear(mx.array(pred_masks), size))

    def binary_masks(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """`upsample(pred_masks, size) > 0`."""
        return self.upsample(pred_masks, size) > 0

    def networks(self) -> tuple[()]:
        """No PyTorch network: every weight lives on MLX."""
        return ()


RUNNERS = {"portable_mlx": MlxPortable}
