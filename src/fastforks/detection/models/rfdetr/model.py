"""RF-DETR: square bilinear RGB resize, ImageNet normalization, the pinned upstream network and PostProcess.

PostProcess takes the top `num_select` (query, class) pairs of the sigmoid scores; the COCO category ids are mapped to
`coco-80` and the unused ids dropped. Seg variants upsample the selected mask logits to the input size (> 0).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import Inert
from fastforks._core.instances import bounded_binary_masks
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.detection._runner import Forward, Runner, joined, list_graphs, sizes, split_kept
from fastforks.kernels import rfdetr_input, sam3_fpn
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.rfdetr.build import channels_last_projector, export_path, network

from .params import MEAN, STD, Params
from .params import class_map as class_ids

if TYPE_CHECKING:
    from collections.abc import Generator

    from fastforks.detection._runner import Context

RAW = ("pred_boxes", "pred_logits", "pred_masks")  # forward_export's output order


_WIDE_SEG_M_FC2 = ContextVar("rfdetr_portable_wide_seg_m_fc2", default=False)


@contextmanager
def _seg_m_fc2_scope(*, enabled: bool) -> Generator[None]:
    token = _WIDE_SEG_M_FC2.set(enabled)
    try:
        yield
    finally:
        _WIDE_SEG_M_FC2.reset(token)


def _portable_seg_m_fc2(self: torch.nn.Linear, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - Linear keyword
    if not torch.compiler.is_compiling() and not torch.jit.is_tracing() and _WIDE_SEG_M_FC2.get():
        from fastforks.shared.rfdetr.kernels import _wide_fc2  # noqa: PLC0415 - CUDA FP16 path only

        return _wide_fc2(self, input)
    return torch.nn.Linear.forward(self, input)


def class_map(num_ids: int) -> torch.Tensor:
    """COCO category id (index) -> `coco-80` label; -1 for id 0 and the unused ids."""
    return torch.from_numpy(class_ids(num_ids))


_MASK_RESIZE_PIXELS = 8 << 20  # at most 32 MiB of temporary float32 output, except for one larger mask


def _resize_masks(masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(masks, size=size, mode="bilinear", align_corners=False)


class Portable(Runner):
    """The pinned upstream network; float16 on CUDA, PostProcess in float32."""

    dtypes = ("float32", "float16")
    batch = None  # `detect_batch`: a batch of images in one network call (Seg pastes the masks per image)
    lists = True
    compiled_methods = ("__call__", "detect_batch")
    Params = Params
    _wide_seg_m_fc2 = False

    def __init__(self, ctx: Context) -> None:
        """Build lazily with optional libraries, load checked weights and prepare normalization."""
        super().__init__(ctx)
        self.net = network(ctx.params)
        state = dict(ctx.state_dict(key="model", strip="", extra={("argparse", "Namespace"): Inert}))
        # Upstream models/weights.py: the empty keypoint-schema buffer is deterministic and absent from these
        # detection checkpoints; every other key is checked strictly.
        state.setdefault("_kp_active_mask", self.net.get_buffer("_kp_active_mask"))
        # Upstream models/weights.py: a checkpoint trained with more queries (Seg L: 300) keeps the first
        # `num_queries` of each of the `group_detr` query groups.
        p = ctx.params
        for k in ("refpoint_embed.weight", "query_feat.weight"):
            w = state[k]
            if w.shape[0] != p.num_queries * p.group_detr and w.shape[0] % p.group_detr == 0:
                state[k] = w.view(p.group_detr, -1, w.shape[-1])[:, : p.num_queries].reshape(-1, w.shape[-1])
        self.net.load_state_dict(state)
        self.net = self.net.eval().to(ctx.device, ctx.torch_dtype)
        if ctx.device.type == "cuda":
            channels_last_projector(self.net)
        self._wide_seg_m_fc2 = (
            sys.platform == "linux"
            and ctx.mode == "portable"
            and ctx.device.type == "cuda"
            and ctx.torch_dtype == torch.float16
            and ctx.variant.ref == "rf-detr-seg-m-coco@1"
            and ctx.user_weights is None
            and ctx.user_state is None
        )
        if self._wide_seg_m_fc2:
            # Only the final six DINO-S projections need the wider bias sum.
            layers = cast("Any", self.net).backbone[0].encoder.encoder.encoder.layer
            for block in layers[-6:]:
                override(block.mlp.fc2, _portable_seg_m_fc2)
        export_path(self.net)  # the authors' inference path (their float16 benchmark row uses it)
        from fastforks.shared.rfdetr.net.models.postprocess import (  # noqa: PLC0415 - lazy: heavy vendored import
            PostProcess,
        )

        self.postprocess = PostProcess(num_select=ctx.params.num_select)
        self.ids = class_map(ctx.params.num_classes + 1).to(ctx.device)
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        """The network input of a batch: the square resized images, normalised in the upstream operation order."""
        size = self.ctx.params.resolution
        resized = F.interpolate(image.float(), size=(size, size), mode="bilinear", align_corners=False)
        return ((resized - self.mean) / self.std).to(self.ctx.torch_dtype)

    def _raw(self, images: torch.Tensor | list[torch.Tensor]) -> dict[str, torch.Tensor]:
        return dict(zip(RAW, self.net(joined(images, self._prepare)), strict=False))

    def _segmentation_raw(self, images: torch.Tensor | list[torch.Tensor]) -> dict[str, torch.Tensor]:
        if self._wide_seg_m_fc2 and not (
            torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled()
        ):
            with _seg_m_fc2_scope(enabled=True):
                return self._raw(images)
        return self._raw(images)

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """Every detection above the threshold (best first, at most `max_detections`), in input pixels."""
        return self.detect_batch(image, score_threshold)[0]

    def _finish_segmentation(
        self,
        raw: dict[str, torch.Tensor],
        size: list[tuple[int, int]],
        score_threshold: float,
    ) -> list[dict[str, torch.Tensor]]:
        """Per image: the COCO mapping and detection cap before gathering and resizing any mask planes."""
        post = self.postprocess
        scores, labels, queries = post._select_topk(raw["pred_logits"].float())  # noqa: SLF001 - upstream stable ties
        labels = self.ids[labels]
        target = device_tensor(size, device=scores.device)
        boxes = post._gather_and_scale_boxes(raw["pred_boxes"].float(), queries, target)  # noqa: SLF001
        keep = (labels >= 0) & (scores > score_threshold)
        # Multiple classes can select the same query. Keep their order, including ties.
        outs = split_kept(
            keep, self.ctx.params.max_detections, boxes=boxes, scores=scores, labels=labels, queries=queries
        )
        for i, out in enumerate(outs):
            out["masks"] = self._paste(raw["pred_masks"], i, out.pop("queries"), size[i])
        return outs

    def _paste(self, logits: torch.Tensor, i: int, queries: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """The bool masks `[N, H, W]` of the `queries` of image `i` at its size."""
        planes = logits[i].index_select(0, queries).float()
        return bounded_binary_masks(planes[:, None], size, _resize_masks, _MASK_RESIZE_PIXELS, chunk_cpu=True)[:, 0]

    def detect_batch(
        self, images: torch.Tensor | list[torch.Tensor], score_threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` for every image of `images` (`[B, 3, H, W]` or a list), one network call."""
        if self.ctx.params.segmentation_head:
            return self._finish_segmentation(self._segmentation_raw(images), sizes(images), score_threshold)
        scores, boxes, labels = self._selected(images, device_tensor(sizes(images), device=images[0].device))
        keep = (labels >= 0) & (scores > score_threshold)
        return split_kept(keep, self.ctx.params.max_detections, boxes=boxes, scores=scores, labels=labels)

    def _selected(self, images: torch.Tensor | list[torch.Tensor], size: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Box models: `_post` of the network outputs of `images` at their `size` `[B, 2]` (height, width)."""
        return self._post(self._raw(images), size)

    def _post(self, raw: dict[str, torch.Tensor], size: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """PostProcess of the network outputs `raw`: scores, boxes, labels of `num_select` rows per image.

        Box models only: their PostProcess ignores the score threshold, so this is one fixed-shape computation.
        """
        raw = {k: v.float() for k, v in raw.items()}
        rs = self.postprocess(raw, target_sizes=size)  # num_select rows per image
        scores, boxes = torch.stack([r["scores"] for r in rs]), torch.stack([r["boxes"] for r in rs])
        return scores, boxes, self.ids[torch.stack([r["labels"] for r in rs])]

    def module(self) -> torch.nn.Module:
        """The network with its input handling: RGB `[B, 3, H, W]` in [0, 1] -> raw outputs.

        Boxes `[B, Q, 4]` (centre x / y, width, height; 0..1), class logits `[B, Q, 91]` (sigmoid; index = COCO
        category id) and, for Seg, mask logits `[B, Q, h, w]`.
        """
        names = ("boxes", "logits", "masks")[: 2 + self.ctx.params.segmentation_head]

        def fn(_net: Any, image: torch.Tensor) -> tuple[torch.Tensor, ...]:  # noqa: ANN401 - vendored network
            if self._wide_seg_m_fc2 and not torch.compiler.is_compiling() and _WIDE_SEG_M_FC2.get():
                # A raw module call can be nested in a hook on the public model.
                with _seg_m_fc2_scope(enabled=False):
                    raw = self._raw(image)
            else:
                raw = self._raw(image)
            return tuple(raw[k] for k in RAW[: len(names)])

        return Forward(self.net, fn, output_names=names, query_scores=lambda logits: logits.sigmoid().amax(-1))


class Kernels(Portable):
    """Half-precision upstream network: flash attention, fvm_conv depthwise, fused GEMMs, CUDA graph."""

    uint8_input = True
    module = Runner.module  # custom attention is not an exportable PyTorch operator

    def __init__(self, ctx: Context) -> None:
        """Load the same weights, then replace the DINOv2 attention with the declared kernel backend."""
        super().__init__(ctx)
        from fastforks.shared.rfdetr.kernels import (  # noqa: PLC0415 - CUDA backend only
            prepare_graph,
            use_fast_attention,
            use_fast_blocks,
            use_fast_layers,
        )

        use_fast_attention(self.net)
        use_fast_blocks(self.net)
        use_fast_layers(self.net)
        # The authors offer this fixed-shape inference path and spatial-tensor cache for graph capture.
        prepare_graph(self.net)
        # Seg: the network; box models: network and PostProcess (`_top`), which take the size as a graph input
        self.graphs = list_graphs(GraphCache)(self.net if ctx.params.segmentation_head else self._top)
        self._borrow_seg_masks = (
            ctx.params.segmentation_head
            and ctx.device.type == "cuda"
            and sys.platform == "linux"
            and torch.cuda.get_allocator_backend() == "native"
        )

    def detect_batch(
        self, images: torch.Tensor | list[torch.Tensor], score_threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        """On native CUDA replay, select masks before copying or widening the graph-owned logits."""
        if not self._borrow_seg_masks:
            return super().detect_batch(images, score_threshold)
        x, size = joined(images, self._input), sizes(images)

        def selected(raw: tuple[torch.Tensor, ...]) -> list[dict[str, torch.Tensor]]:
            return self._finish_segmentation(dict(zip(RAW, raw, strict=True)), size, score_threshold)

        out = self.graphs.run((x.device, x.dtype, tuple(x.shape)), x, post=selected)
        return selected(self.net(x)) if out is None else out

    def _paste(self, logits: Any, i: int, queries: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:  # noqa: ANN401
        """The same of the logits' factors: the product of the kept queries only, resized and compared in one launch."""
        query, pixels = (t[i] for t in logits)
        rows, bias = query.index_select(0, queries), cast("Any", self.net).segmentation_head.bias
        planes = torch.addmm(bias, rows, pixels.flatten(1), out_dtype=torch.float32)
        return sam3_fpn.bilinear_mask(planes.view(len(rows), 1, *pixels.shape[1:]), size)[:, 0]

    def _top(self, x: torch.Tensor, size: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Box models: `_post` of the network outputs of the prepared input `x`, the graph's forward."""
        return self._post(dict(zip(RAW, self.net(x), strict=False)), size)

    def _input(self, image: torch.Tensor) -> torch.Tensor:
        return rfdetr_input.prepare(image, self.mean, self.std, self.ctx.params.resolution)

    def _selected(self, images: torch.Tensor | list[torch.Tensor], size: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = joined(images, self._input)
        out = self.graphs.run((x.device, x.dtype, tuple(x.shape)), x, size)
        return self._top(x, size) if out is None else out

    def _raw(self, images: torch.Tensor | list[torch.Tensor]) -> dict[str, torch.Tensor]:
        x = joined(images, self._input)
        if not self.ctx.params.segmentation_head:  # the graph holds `_top`
            return dict(zip(RAW, self.net(x), strict=False))
        raw = self.graphs.run((x.device, x.dtype, tuple(x.shape)), x)
        if raw is None:
            raw = self.net(x)
        return dict(zip(RAW, cast("tuple[torch.Tensor, ...]", raw), strict=False))

    def release_graphs(self) -> None:
        """Release the fixed-input graph and its private memory pool."""
        self.graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
