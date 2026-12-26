"""RF-DETR Keypoint: square bilinear RGB resize, ImageNet normalization, person queries and COCO joints.

The pinned upstream PostProcess preserves uncertainty-fused person scores and per-joint findability confidence.
The background slot has no joints; only the person class is returned. No NMS or GT person boxes are used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn.functional as F

from fastforks._core.upload import device_tensor
from fastforks.kernels import rfdetr_input
from fastforks.pose._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.rfdetr.build import loaded
from fastforks.shared.rfdetr.net import channels_last_projector, corner_boxes, log_mean_trace, select_top

from .params import MEAN, PERSON, STD, TRACE_ALPHA, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context


RAW = ("pred_boxes", "pred_logits", "pred_keypoints")  # the network's output order


class Portable(Runner):
    """The network with preprocessing and float32 coordinate decoding."""

    needs_boxes: ClassVar[bool] = False
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Load the checked weights and prepare the normalization."""
        super().__init__(ctx)
        self.net = loaded(ctx).to(ctx.device, ctx.torch_dtype)
        if ctx.device.type == "cuda":
            channels_last_projector(self.net)
            if ctx.mode == "portable" and ctx.dtype == "float16":
                for block in cast("Any", self.net).backbone[0].encoder.encoder.encoder.layer:
                    block.attention.attention.pack()
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        """Normalize the square resized image in the upstream operation order."""
        size = self.ctx.params.resolution
        resized = F.interpolate(image.float(), size=(size, size), mode="bilinear", align_corners=False)
        return ((resized - self.mean) / self.std).to(self.ctx.torch_dtype)

    def _raw(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        return dict(zip(RAW, self.net(self._prepare(image)), strict=True))

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002
        """Decode the preview checkpoint's person slot with a single output compaction."""
        raw = self._raw(image)
        obj, labels, query = select_top(raw["pred_logits"].float(), self.ctx.params.num_select)
        height, width = image.shape[-2:]
        size = device_tensor([[height, width]], device=image.device)
        xyxy = corner_boxes(raw["pred_boxes"].float(), query, size)[0]
        joints = self.ctx.params.num_keypoints
        points = raw["pred_keypoints"][0, :, joints:].index_select(0, query[0]).float()
        scores = (obj[0].log() - TRACE_ALPHA * log_mean_trace(points)).sigmoid().clamp_max_(1 - 2**-24)
        keep = ((labels[0] == PERSON) & (scores > self.ctx.params.score_threshold)).nonzero().flatten()
        kept = points.index_select(0, keep)
        return {
            "keypoints": kept[..., :2] * size[0].flip(0),
            "keypoint_scores": kept[..., 2].sigmoid(),
            "boxes": xyxy.index_select(0, keep),
            "scores": scores.index_select(0, keep),
        }

    def module(self) -> torch.nn.Module:
        """Resize/normalize RGB `[B,3,H,W]` in [0,1], then return raw boxes, logits and keypoints."""

        def fn(_net: Any, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # noqa: ANN401 - the network
            raw = self._raw(image)
            return raw["pred_boxes"], raw["pred_logits"], raw["pred_keypoints"]

        return Forward(self.net, fn, output_names=("boxes", "logits", "keypoints"))


class Kernels(Portable):
    """The network in float16 with packed-QKV flash backbone attention, fused GEMMs and convs."""

    uint8_input = True
    module = Runner.module  # custom attention is not an exportable PyTorch operator

    def __init__(self, ctx: Context) -> None:
        """Load the same weights, then put the network on the kernels."""
        super().__init__(ctx)
        from fastforks.shared.rfdetr.kernels import use_kernels  # noqa: PLC0415 - CUDA backend only

        use_kernels(self.net)
        self.graphs = GraphCache(self.net, graphs=1)

    def _raw(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        x = rfdetr_input.prepare(image, self.mean, self.std, self.ctx.params.resolution)
        raw = self.graphs.run((x.device, x.dtype, tuple(x.shape)), x)
        if raw is None:
            raw = self.net(x)
        return dict(zip(RAW, cast("tuple[torch.Tensor, ...]", raw), strict=True))

    def release_graphs(self) -> None:
        """Release the fixed network-input graph and its private memory pool."""
        self.graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
