"""The prompt side of a SAM family's MLX runner (`mobile_sam`, `sam`, `sam_hq`): `predict`, `upsample`, `binary_masks`.

`PromptSide` is mixed in before the family's `Portable` runner. The prompts come in as the task's PyTorch tensors,
are scaled into the encoder frame in numpy float64 and run on MLX (`fastforks.shared.mlx_sam_heads`); the masks go
out as PyTorch tensors. Nothing here imports mlx before a model is loaded on `"mlx"`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.shared.mlx_sam_heads import MlxDecoder, MlxPrompts, Twins

__all__ = ["MASK_RESIZE_PIXELS", "PromptSide"]

MASK_RESIZE_PIXELS = 64 << 20  # as `_runner`'s: at most 256 MiB of live float32 resize output per prompt group


class PromptSide:
    """`predict`, `upsample` and `binary_masks` on `mlx_prompts` / `mlx_decoder`.

    The runner builds `twins`, `mlx_prompts` and `mlx_decoder` (the image embedding, and `sam_hq`'s HQ feature, come
    back out of `twins` without a copy).
    """

    ctx: Any
    twins: Twins
    mlx_prompts: MlxPrompts
    mlx_decoder: MlxDecoder

    def predict(  # noqa: PLR0913 - one argument per prompt kind
        self,
        features: dict[str, torch.Tensor],
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
        multimask: bool,
    ) -> dict[str, torch.Tensor]:
        """Upstream `SamPredictor.predict_torch` (prompts scaled like `ResizeLongestSide.apply_coords`)."""
        from fastforks._core.mlx import mx, to_mx, to_torch  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_sam_heads import preprocess_shape  # noqa: PLC0415 - imports mlx

        (h, w), s = size, self.ctx.params.image_size
        nh, nw = preprocess_shape(h, w, s)
        xy = np.array([nw / w, nh / h], dtype=np.float64)
        pts = None if points is None or labels is None else (points.double().cpu().numpy() * xy).astype(np.float32)
        lab = None if points is None or labels is None else labels.cpu().numpy()
        box = None
        if boxes is not None:
            box = (boxes.double().cpu().numpy().reshape(-1, 2, 2) * xy).astype(np.float32).reshape(-1, 4)
        sparse = self.mlx_prompts.sparse(pts, lab, box)
        p = sparse.shape[0] if sparse is not None else 1 if masks is None else masks.shape[0]  # upstream's batch
        dense = self.mlx_prompts.no_mask
        if masks is not None:
            dense = self.mlx_prompts.dense(to_mx(masks.float().cpu().permute(0, 2, 3, 1)))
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
        return {"pred_masks": to_torch(low), "iou_scores": to_torch(iou)}

    def _resize(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> mx.array:
        from fastforks._core.mlx import to_mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_sam_heads import postprocess  # noqa: PLC0415 - imports mlx

        return postprocess(to_mx(pred_masks.float().cpu()), size, self.ctx.params.image_size)

    def upsample(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Upstream `Sam.postprocess_masks` on MLX: one matrix product per axis."""
        from fastforks._core.mlx import to_torch  # noqa: PLC0415 - imports mlx

        return to_torch(self._resize(pred_masks, size))

    def binary_masks(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """The foreground masks `[P, M, H, W]`: the resize thresholded on MLX, a group of prompts at a time."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        group = max(1, MASK_RESIZE_PIXELS // max(1, pred_masks.shape[1] * size[0] * size[1]))
        out = []
        for start in range(0, len(pred_masks), group):
            m = self._resize(pred_masks[start : start + group], size) > 0
            mx.eval(m)
            out.append(torch.from_numpy(np.array(m)))
        return torch.cat(out) if len(out) > 1 else out[0]
