"""SAM 2.1 on Apple MLX, NumPy in and out: image prompts import no PyTorch from a warm conversion cache.

The image encoder is `mlx_net`, the prompt side `mlx_heads`, the video tracker `mlx_video`. The input is upstream
`SAM2Transforms` (antialiased bilinear resize to the square: `shared.mlx_resize`, bit for bit PyTorch's on the CPU,
then mean / std), the prompts are prepared in NumPy, the masks resized bilinearly on MLX. The weights come from the
conversion cache; `model` and `video` (PyTorch) are imported only for a first load, which converts the checkpoint, or if
the cached structure does not suffice. Video tracking is NumPy in and out as well.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD, mean_std
from fastforks._core.runner import host
from fastforks.promptable_segmentation._sam_mlx import SamArrays

from .params import LOGIT_CLAMP, PATCH_STRIDE, STRIDE, Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.mlx import mx
    from fastforks.promptable_segmentation._runner import Context

    from .mlx_video import MlxTracker

__all__ = ["RUNNERS", "MlxPortable"]


class MlxPortable(SamArrays):
    """Apple MLX: the image encoder (`mlx_net`), the prompt side (`mlx_heads`) and the video tracker (`mlx_video`)."""

    Params = Params
    uint8_input = False  # the antialiased resize is of the float image
    low_res_clamp = LOGIT_CLAMP
    video = True
    layout = "sam2-mlx-v1"  # the conversion cache's layout tag (see `mlx_heads.LAYOUT`)

    def __init__(self, ctx: Context) -> None:
        """The MLX networks from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_heads  # noqa: PLC0415 - imports mlx

        def make(net: Any) -> tuple[Any, mlx_heads.MlxPrompts, mlx_heads.MlxDecoder]:  # noqa: ANN401
            encoder = self._mlx_encoder(net, ctx.params.image_size // PATCH_STRIDE)
            prompts = mlx_heads.MlxPrompts(net.sam_prompt_encoder)
            return encoder, prompts, mlx_heads.MlxDecoder(net.sam_mask_decoder, prompts.dense_pe)

        self.mlx, self.mlx_prompts, self.mlx_decoder = mlx_port.recorded(
            ctx,
            self.layout,
            make,
            real=lambda: self._real_net(ctx),
            skeleton=lambda: self._skeleton_net(ctx),
            sources=self._sources(),
        )
        self._mlx_video: MlxTracker | None = None

    def _sources(self) -> tuple[Path, ...]:
        """The files whose code shapes the cached arrays."""
        from . import mlx_heads  # noqa: PLC0415 - imports mlx

        return (*mlx_heads.SOURCES, Path(__file__), Path(__file__).with_name("model.py"))

    def _real_net(self, ctx: Context) -> Any:  # noqa: ANN401 - the upstream network with its weights
        from .model import _net  # noqa: PLC0415 - imports torch: a first load

        return _net(ctx)

    def _skeleton_net(self, ctx: Context) -> Any:  # noqa: ANN401 - the same network, no weights
        from .model import Sam2Image  # noqa: PLC0415 - imports torch: the torch skeleton

        return Sam2Image(ctx.params)

    def _mlx_encoder(self, net: Any, tokens: int) -> Any:  # noqa: ANN401 - upstream network -> the MLX image encoder
        """The Hiera trunk and the folded neck of `net` on MLX (`mlx_net.MlxEncoder`)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        trunk = net.image_encoder.trunk
        return mlx_net.MlxEncoder(trunk, mlx_net.neck_of(net), mlx_net.pos_of(trunk, tokens), self.ctx.dtype)

    def embed(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Image embedding `[1, 256, 64, 64]` and the projected high-resolution maps, float32."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx.features(self._input(image))
        mx.eval(*out)
        return {k: self.twins.host(a) for k, a in zip(("image_embed", "feat_s1", "feat_s0"), out, strict=True)}

    def _input(self, image: np.ndarray) -> mx.array:
        """`[1, 3, H, W]` RGB in `[0, 1]` -> the normalised `[1, S, S, 3]` encoder input (`fast.prepare`)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_resize import antialias_bilinear  # noqa: PLC0415 - imports mlx

        s, io = self.ctx.params.image_size, self.ctx.io
        x = antialias_bilinear(mx.array(np.ascontiguousarray(image, np.float32)), (s, s)).transpose(0, 2, 3, 1)
        if io.input == "0-255":
            return x * 255
        if (norm := mean_std(io)) is None:
            return x
        mean, std = (mx.array(np.asarray(v, np.float32)) for v in norm)
        return (x - mean) / std

    def _prompts(
        self,
        size: tuple[int, int],
        points: np.ndarray | None,
        labels: np.ndarray | None,
        boxes: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Upstream `_prep_prompts`: the box corners (labels 2 / 3) then the points, in encoder-input pixels."""
        (h, w), s = size, self.ctx.params.image_size
        wh = np.array([w, h], dtype=np.float32)
        coords, labs = [], []
        if boxes is not None:
            b = np.asarray(boxes, np.float32).reshape(-1, 2, 2)
            coords.append(b / wh * s)
            labs.append(np.broadcast_to(np.array([[2, 3]]), (len(b), 2)))
        if points is not None and labels is not None:
            coords.append(np.asarray(points, np.float32) / wh * s)
            labs.append(np.asarray(labels))
        return (np.concatenate(coords, 1), np.concatenate(labs, 1).astype(np.int32)) if coords else None

    def predict(  # noqa: PLR0913 - one argument per prompt kind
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
        """Upstream `SAM2ImagePredictor._predict` (logits before the clamp): one graph on MLX."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        pts, a = self._prompts(size, points, labels, boxes), self.twins.array
        p = pts[0].shape[0] if pts is not None else 1 if masks is None else masks.shape[0]  # upstream's batch
        sparse = None if pts is None else self.mlx_prompts.sparse(*pts)
        dense = self.mlx_prompts.no_mask
        if masks is not None:
            dense = self.mlx_prompts.dense(mx.array(np.ascontiguousarray(masks[:, 0], np.float32)))
        embed, s0, s1 = a(features["image_embed"]), a(features["feat_s0"]), a(features["feat_s1"])
        low, iou = self.mlx_decoder.predict(embed, dense, sparse, s0, s1, p, multimask=multimask)
        mx.eval(low, iou)
        return {"pred_masks": np.array(low.astype(mx.float32)), "iou_scores": np.array(iou.astype(mx.float32))}

    def _resize(self, pred_masks: np.ndarray, size: tuple[int, int]) -> mx.array:
        """Upstream `SAM2Transforms.postprocess_masks`: bilinear to the input size."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_resize import bilinear  # noqa: PLC0415 - imports mlx

        return bilinear(mx.array(np.ascontiguousarray(pred_masks, np.float32)), size)

    def _foreground(self, pred_masks: np.ndarray, size: tuple[int, int]) -> mx.array:
        """`_resize(...) > 0` in one kernel, bit for bit."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_resize import bilinear_positive  # noqa: PLC0415 - imports mlx

        return bilinear_positive(mx.array(np.ascontiguousarray(pred_masks, np.float32)), size)

    def _mlx_tracker(self) -> MlxTracker:
        """The video modules on MLX, built on the first `video` call (from the conversion cache, as the image side)."""
        if self._mlx_video is None:
            from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

            from . import mlx_heads, mlx_video  # noqa: PLC0415 - imports mlx

            ctx = self.ctx
            tokens = ctx.params.image_size // STRIDE

            def real() -> object:
                from .video import VideoModules  # noqa: PLC0415 - imports torch: a first load

                return VideoModules.load(ctx.state_dict(key="model"), tokens, f"{ctx.variant.ref} checkpoint")

            def skeleton() -> object:
                import torch  # noqa: PLC0415 - the torch skeleton

                from fastforks._core.deferred_init import skipped_init  # noqa: PLC0415 - imports torch

                from .video import VideoModules  # noqa: PLC0415 - imports torch

                # Unfilled CPU tensors (6 M parameters), not the meta device: the vendored modules' `torch.arange`
                # and products there, and the layer-scale fold, would import `torch._dynamo` (about 1 s).
                with torch.device("cpu"), skipped_init():
                    return VideoModules(tokens)

            self._mlx_video = mlx_port.recorded(
                ctx,
                mlx_heads.VIDEO_LAYOUT,
                lambda mods: mlx_video.MlxTracker(
                    mods, self.mlx, self.mlx_prompts, self.mlx_decoder, ctx.dtype, ctx.params.image_size
                ),
                real=real,
                skeleton=skeleton,
                sources=mlx_heads.SOURCES,
            )
        return self._mlx_video

    @host
    def track(  # noqa: PLR0913 - one argument per prompt kind
        self,
        frames: Callable[[int], np.ndarray],
        n_frames: int,
        size: tuple[int, int],
        *,
        points: np.ndarray | None,
        labels: np.ndarray | None,
        boxes: np.ndarray | None,
        masks: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """`SAM2VideoPredictor`, the whole loop on MLX (`mlx_video.MlxTracker.track`)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.frame_prefetch import prefetch  # noqa: PLC0415 - only video needs it

        from .mlx_video import frame  # noqa: PLC0415 - imports mlx

        tracker, ctx = self._mlx_tracker(), self.ctx
        s, io = ctx.params.image_size, ctx.io
        coords = labs = mask = None
        if masks is not None:
            mask = tracker.prompt_mask(mx.array(np.ascontiguousarray(masks, np.float32)))
            p = mask.shape[0]
        else:
            pts = self._prompts(size, points, labels, boxes)
            if pts is None:
                msg = "SAM 2 video: no point / box prompt"
                raise ValueError(msg)
            coords, labs = pts
            p = coords.shape[0]
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if io.input == "imagenet" else (io.mean, io.std)
        feed = prefetch(lambda t: frame(np.asarray(frames(t), np.float32), s, mean, std), n_frames)
        kf = ctx.params.kf_score_weight if ctx.params.samurai else None
        return tracker.track(feed, n_frames, size, p, coords=coords, labels=labs, mask=mask, kf_weight=kf)


RUNNERS = {"portable_mlx": MlxPortable}
