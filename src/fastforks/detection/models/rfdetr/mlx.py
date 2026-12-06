"""RF-DETR on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`shared.rfdetr.mlx_net`, with its square bilinear resize and
ImageNet normalization) is read from the conversion cache (`mlx_port.recorded`: the first load of a variant converts
the checkpoint, which imports torch); the top-k selection (upstream's `PostProcess`), the box scaling, the class map
and the mask upsampling run in NumPy. `model.py` keeps the torch runners.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks.detection._nms_host import top_k_stable
from fastforks.detection._runner import Runner

from .params import MEAN, STD, Params, class_map

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

_LAYOUT = "rfdetr-detection-v2"  # the conversion cache's layout tag of `shared.rfdetr.mlx_net` (bump with its arrays)
_MASK_CHUNK = 16  # masks upsampled at a time


def _taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`F.interpolate(mode="bilinear", align_corners=False)`'s lower and upper source index and upper weight."""
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * np.float32(n_in / n_out) - 0.5, 0)
    lo = np.minimum(src.astype(np.int64), n_in - 1)
    return lo, np.minimum(lo + 1, n_in - 1), (src - lo).astype(np.float32)


def upsample(masks: np.ndarray, height: int, width: int) -> np.ndarray:
    """Float32 mask logits `[K, h, w]` -> boolean `[K, height, width]`: bilinear resize, then `> 0`."""
    out = np.empty((masks.shape[0], height, width), bool)
    y0, y1, fy = _taps(masks.shape[1], height)
    x0, x1, fx = _taps(masks.shape[2], width)
    for s in range(0, masks.shape[0], _MASK_CHUNK):
        m = masks[s : s + _MASK_CHUNK]
        rows = m[:, y0] * (1 - fy)[None, :, None] + m[:, y1] * fy[None, :, None]
        out[s : s + _MASK_CHUNK] = (rows[:, :, x0] * (1 - fx) + rows[:, :, x1] * fx) > 0
    return out


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations, one image per network call."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    batch = None  # `detect_batch`: a batch of images in one network call (Seg: masks per image)
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_dtype import run_dtype  # noqa: PLC0415 - imports mlx
        from fastforks.shared.rfdetr import mlx_net  # noqa: PLC0415

        self.mlx = mlx_port.recorded(
            ctx,
            _LAYOUT,
            lambda net: mlx_net.MlxRFDETR(net, run_dtype(ctx), MEAN, STD),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=(Path(mlx_net.__file__), Path(__file__)),
        )
        self.ids = class_map(ctx.params.num_classes + 1)

    def real(self, ctx: Context) -> object:
        """The PyTorch network with the checkpoint loaded: float32, CPU (as `model.Portable`)."""
        from fastforks._core.checkpoint import Inert  # noqa: PLC0415 - torch
        from fastforks.shared.rfdetr.build import export_path, network  # noqa: PLC0415

        net = network(ctx.params)
        state = dict(ctx.state_dict(key="model", strip="", extra={("argparse", "Namespace"): Inert}))
        state.setdefault("_kp_active_mask", net.get_buffer("_kp_active_mask"))
        p = ctx.params  # a checkpoint trained with more queries keeps the first `num_queries` of each group
        for k in ("refpoint_embed.weight", "query_feat.weight"):
            w = state[k]
            if w.shape[0] != p.num_queries * p.group_detr and w.shape[0] % p.group_detr == 0:
                state[k] = w.view(p.group_detr, -1, w.shape[-1])[:, : p.num_queries].reshape(-1, w.shape[-1])
        net.load_state_dict(state)
        net = net.eval()
        export_path(net)
        return net

    def skeleton(self, ctx: Context) -> object:
        """The same modules without weights."""
        from fastforks.shared.rfdetr.build import export_path, network  # noqa: PLC0415 - torch

        net = network(ctx.params).eval()
        export_path(net)
        return net

    def raw(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """float32 boxes (cxcywh, normalised), logits and (Seg) mask logits of RGB `[1, 3, H, W]` in [0, 1]."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx.raw(mx.array(np.ascontiguousarray(image, np.float32)))
        mx.eval(out)
        return {k: np.array(v, copy=False).astype(np.float32) for k, v in out.items()}

    def detections(
        self, raw: dict[str, np.ndarray], height: int, width: int, threshold: float
    ) -> dict[str, np.ndarray]:
        """`Portable`'s selection: the top `num_select` (query, class) pairs above `threshold`, best first."""
        p: Params = self.ctx.params
        logits = raw["pred_logits"][0]  # [Q, C]
        classes = logits.shape[-1]
        prob = (1 / (1 + np.exp(-logits.astype(np.float32).reshape(-1)))).astype(np.float32)
        order = top_k_stable(prob, p.num_select)  # ties: ascending flat index
        query, labels, scores = order // classes, self.ids[order % classes], prob[order]
        cxcywh = raw["pred_boxes"][0][query]
        xyxy = np.concatenate([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], 1)
        scale = np.array([width, height, width, height], np.float32)
        xyxy = np.clip(xyxy * scale, 0.0, scale)
        keep = np.flatnonzero((labels >= 0) & (scores > threshold))[: p.max_detections]
        out = {"boxes": xyxy[keep].astype(np.float32), "scores": scores[keep], "labels": labels[keep]}
        if "pred_masks" in raw:
            out["masks"] = upsample(raw["pred_masks"][0][query[keep]], height, width)
        return out

    def detect_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, score_threshold: float
    ) -> list[dict[str, np.ndarray]]:
        """The detections of each image of `[B, 3, H, W]`, one network call each."""
        h, w = images.shape[-2:]
        return [self.detections(self.raw(images[i : i + 1]), h, w, score_threshold) for i in range(images.shape[0])]

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """Every detection above the threshold (best first, at most `max_detections`), in input pixels."""
        return self.detect_batch(image, score_threshold)[0]


RUNNERS = {"portable_mlx": MlxPortable}
