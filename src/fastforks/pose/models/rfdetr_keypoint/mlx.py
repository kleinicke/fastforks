"""RF-DETR Keypoint on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`shared.rfdetr.mlx_net`, with its square bilinear resize and
ImageNet normalization) is read from the conversion cache (`mlx_port.recorded`: the first load of a variant converts
the checkpoint, which imports torch); the top-k selection, the box scaling and the uncertainty-fused person scores
(upstream's `PostProcess`, as `model.Portable.__call__`) run in NumPy. `model.py` keeps the torch runners.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.pose._runner import Runner

from .params import MEAN, PERSON, STD, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

_LAYOUT = "rfdetr-keypoint-v2"  # the conversion cache's layout tag of `shared.rfdetr.mlx_net` (bump with its arrays)
_MAX_SCORE = np.float32(1 - 2**-24)  # the public contract: strictly below 1


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1 / (1 + np.exp(-x.astype(np.float32)))).astype(np.float32)


def _logsumexp(x: np.ndarray) -> np.ndarray:
    """`torch.logsumexp(x, -1)` of float32 `x`."""
    top = x.max(-1, keepdims=True)
    return (top + np.log(np.exp(x - top).sum(-1, keepdims=True)))[..., 0]


def log_mean_trace(points: np.ndarray) -> np.ndarray:
    """`PostProcess._keypoint_log_mean_trace`: float32 `[..., K, D]` -> the log findability-weighted mean trace."""
    log_t1 = -2.0 * points[..., 4]
    log_t2 = -2.0 * points[..., 6]
    log_t3 = 2.0 * np.log(np.maximum(np.abs(points[..., 5]), 1e-12)) + log_t1 + log_t2
    log_trace = _logsumexp(np.stack([log_t1, log_t2, log_t3], -1))
    log_w = np.log(np.maximum(_sigmoid(points[..., 2]), 1e-12))
    return _logsumexp(log_trace + log_w) - _logsumexp(log_w)


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations, one image per call."""

    dtypes = ("float32", "float16")
    Params = Params
    arrays = "numpy"
    needs_boxes: ClassVar[bool] = False
    batch = 1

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

    def real(self, ctx: Context) -> object:
        """The PyTorch network with the checkpoint loaded: float32, CPU (as `model.Portable`)."""
        from fastforks._core.checkpoint import Inert  # noqa: PLC0415 - torch
        from fastforks.shared.rfdetr.build import network  # noqa: PLC0415

        net = network(ctx.params)
        state = dict(ctx.state_dict(key="model", strip="", extra={("argparse", "Namespace"): Inert}))
        for layer in (0, 2):  # the obsolete, unused keypoint projection upstream ignores
            for suffix in ("weight", "bias"):
                state.pop(f"keypoint_head.keypoint_proj.{layer}.{suffix}", None)
        net.load_state_dict(state)
        return net.eval()

    def skeleton(self, ctx: Context) -> object:
        """The same modules without weights."""
        from fastforks.shared.rfdetr.build import network  # noqa: PLC0415 - torch

        return network(ctx.params).eval()

    def raw(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """float32 boxes (cxcywh, normalised), logits and keypoints of RGB `[1, 3, H, W]` in [0, 1]."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx.raw(mx.array(np.ascontiguousarray(image, np.float32)))
        mx.eval(out)
        return {k: np.array(v, copy=False).astype(np.float32) for k, v in out.items()}

    def people(self, raw: dict[str, np.ndarray], height: int, width: int) -> dict[str, np.ndarray]:
        """The persons above the threshold (`model.Portable.__call__`)."""
        a: Params = self.ctx.params
        logits = raw["pred_logits"][0]  # [Q, C]
        classes = logits.shape[-1]
        prob = _sigmoid(logits).reshape(-1)
        order = np.argsort(-prob, kind="stable")[: min(a.num_select, prob.size)]  # ties: ascending flat index
        query, labels, scores = order // classes, order % classes, prob[order]
        cxcywh = raw["pred_boxes"][0][query]
        xyxy = np.concatenate([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], 1)
        scale = np.array([width, height, width, height], np.float32)
        xyxy = np.clip(xyxy * scale, 0.0, scale)
        joints = a.num_keypoints_per_class[PERSON]
        points = raw["pred_keypoints"][0][:, joints:][query]
        if a.trace_alpha > 0 and points.shape[-1] >= 7:  # noqa: PLR2004 - upstream Cholesky layout
            fused = np.log(scores) - np.float32(a.trace_alpha) * log_mean_trace(points)
            scores = np.minimum(_sigmoid(fused), _MAX_SCORE)
        keep = np.nonzero((labels == PERSON) & (scores > a.score_threshold))[0]
        kept = points[keep]
        return {
            "keypoints": (kept[..., :2] * np.array([width, height], np.float32)).astype(np.float32),
            "keypoint_scores": _sigmoid(kept[..., 2]),
            "boxes": xyxy[keep].astype(np.float32),
            "scores": scores[keep].astype(np.float32),
        }

    def estimate_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, boxes: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """The people of each image of `[B, 3, H, W]`, one network call each."""
        assert all(b is None for b in boxes)  # noqa: S101 - one-stage: the task API passes no boxes
        h, w = images.shape[-2:]
        return [self.people(self.raw(images[i : i + 1]), h, w) for i in range(images.shape[0])]

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, boxes: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """The people in the image with their keypoints."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        return self.estimate_batch(image, [None])[0]  # ty: ignore[invalid-argument-type]


RUNNERS = {"portable_mlx": MlxPortable}
