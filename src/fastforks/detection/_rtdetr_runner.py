"""Runner base of the RT-DETR-style detection families (RT-DETRv2, D-FINE).

The portable pass, the official postprocessor and the kernels tier (fused convolutions, CUDA graph replay).

A family subclasses `Portable` (its `Params`, `label`, `build`, `float_heads`) and `Kernels`.
"""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.errors import InputError
from fastforks._core.half import fp16_accumulate, tf32_matmul
from fastforks._core.mlx_cast import keep_float32
from fastforks._core.upload import device_tensor
from fastforks.detection._convs import FusedConvs
from fastforks.detection._rtdetr import ConvBn, RepVgg
from fastforks.detection._runner import Forward, Runner, split_kept
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import graph_replay_allowed
from fastforks.shared.pil_resize import pil_bilinear, pil_passes

if TYPE_CHECKING:
    from types import ModuleType

    from fastforks.detection._runner import Context
    from fastforks.shared.cuda_graphs import GraphCache

_SEEN = 64  # fixed: shapes counted towards a capture (GraphCache's default bound)


def prepare(image: torch.Tensor, size: int) -> torch.Tensor:
    """`[B, 3, H, W]` RGB in `[0, 1]` or uint8 levels -> `[B, 3, size, size]` (PIL bilinear on the uint8 image)."""
    x = image.float() if image.dtype == torch.uint8 else image.mul(255).round_()
    if tuple(image.shape[-2:]) != (size, size):
        x = pil_bilinear(x, (size, size))
    return x / 255


class Portable(Runner):
    """Plain PyTorch; float16 backbone, encoder and decoder layers on CUDA (a family sets the hooks above)."""

    dtypes = ("float32", "float16")
    batch = None  # `detect_batch`: a batch of images in one network call
    compiled_methods = ("__call__", "detect_batch")
    label: str  # the family, in messages

    def __init__(self, ctx: Context) -> None:
        """Build the network (BatchNorm folded, RepVGG merged), convert it to the compute dtype on the device."""
        super().__init__(ctx)
        self.mf = torch.channels_last if ctx.device.type == "cuda" else torch.contiguous_format
        self.dt = ctx.torch_dtype
        self.net = self.build(ctx).to(ctx.device, self.dt).to(memory_format=self.mf)
        heads = self.float_heads()
        for m in heads:
            m.float()
        if mlx_wrap.twin_dtype() == "float16":  # the twin of a float16 MLX replay: the same modules stay float32
            keep_float32(*heads)

    def build(self, ctx: Context) -> torch.nn.Module:
        """The network with the checkpoint loaded (BatchNorm folded, RepVGG merged), in eval mode."""
        raise NotImplementedError

    def float_heads(self) -> tuple[torch.nn.Module, ...]:
        """The modules kept in float32 (query selection, box refinement, the heads), as the forward calls them."""
        raise NotImplementedError

    def module(self) -> torch.nn.Module:
        """The network: RGB `[B, 3, H, W]` in `[0, 1]`, H and W multiples of 32 (no resize, no padding; default 640).

        Returns the class logits `[B, 300, 80]` (apply a sigmoid) and the boxes `[B, 300, 4]` (centre x / y, width,
        height; 0..1). The 300 queries are the encoder's top-k, so their order is not stable under small changes.
        """
        return Forward(
            self.net,
            lambda net, x: net(_quantise(x, self.label).to(self.dt)),
            output_names=("logits", "boxes"),
            query_scores=lambda logits: logits.sigmoid().amax(-1),
        )

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """Official postprocessor on one image."""
        return self.detect_batch(image, score_threshold)[0]

    def detect_batch(self, images: torch.Tensor, score_threshold: float) -> list[dict[str, torch.Tensor]]:
        """Official postprocessor on every image of `images` `[B, 3, H, W]`, one network call."""
        p: Any = self.ctx.params
        h, w = images.shape[-2:]
        logits, boxes = self._forward(self._input(images, p.size))
        scores, idx = logits.float().sigmoid().flatten(1).topk(p.num_queries)  # [B, num_queries]
        labels, query = idx % p.num_classes, idx // p.num_classes
        cx, cy, bw, bh = boxes.float().gather(1, query[..., None].expand(-1, -1, 4)).unbind(-1)
        out = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * device_tensor(
            [w, h, w, h], device=boxes.device, dtype=boxes.dtype
        )
        return split_kept(scores >= score_threshold, p.max_detections, boxes=out, scores=scores, labels=labels)

    def _input(self, images: torch.Tensor, size: int) -> torch.Tensor:
        """The network input: `prepare` in the compute dtype and memory format."""
        return prepare(images, size).to(self.dt).contiguous(memory_format=self.mf)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x)


_MULTIPLE = 32  # fixed: the encoder's stride, as `size_range()` (`module()` takes multiples; the model call pads)


def _quantise(x: torch.Tensor, label: str) -> torch.Tensor:
    """`module()`'s input step: RGB rounded to 8 bits, as the model call's; H and W must be multiples of 32."""
    h, w = x.shape[-2:]
    if h % _MULTIPLE or w % _MULTIPLE:
        msg = (
            f"{label} module() / export takes H and W that are multiples of {_MULTIPLE} (it does not pad), got "
            f"{h}x{w}; the model call pads any size"
        )
        raise InputError(msg)
    return x.mul(255).round().div(255)


class Kernels(Portable):
    """cuDNN fused convs (`cudnn_hacc`), fp16-accumulate GEMMs, CUDA graph replay, `detr_ops` input step + attention."""

    conv_modules: tuple[type, ...] = (ConvBn, RepVgg)  # modules whose `cv` runs their convolutions
    convs: type[FusedConvs] = FusedConvs  # how they run
    cudnn_hacc: ModuleType  # the family's kernel libraries, graph cache (its file imports them: card checks)
    detr_ops: ModuleType
    GraphCache: type[GraphCache]
    # float32 heads as TF32 GEMMs: D-FINE-S 800 x 1344 2.79 -> 2.55 ms, COCO-500 mAP same (results/kgap_trt/dfine_ew)
    tf32_heads = True

    def __init__(self, ctx: Context) -> None:
        """Build the network, route its convs through `cudnn_hacc` / cuDNN fused calls."""
        super().__init__(ctx)
        cv = self.convs(self.cudnn_hacc.load(ctx.device), ctx.device)
        for m in self.net.modules():
            if isinstance(m, self.conv_modules):
                m.cv = cv  # ty: ignore[invalid-assignment]
        self.classes = ctx.params.num_classes
        self._capture_at = self.cudnn_hacc.capture_after() + 1  # the call of a shape that captures its graph
        self._graphs = (
            self.GraphCache(
                self._eager,
                graphs=1,
                capture_after=self._capture_at - 1,
                capture_warmup=self.cudnn_hacc.BUILD_AFTER > 0,
            )
            if ctx.params.cuda_graphs
            else None
        )
        self._seen: dict[tuple, int] = {}  # calls per shape until its capture
        self._resize = None  # `torch_resize` where the card lists it: `prepare` in one launch, from uint8 images
        if "torch_resize" in ctx.card.kernel_libs_on(ctx.device):
            from fastforks.kernels import torch_resize  # noqa: PLC0415 - optional kernel library

            self._resize = torch_resize
            self.uint8_input = True  # ty: ignore[invalid-attribute-access] - this instance: no float32 image copy

    def _input(self, images: torch.Tensor, size: int) -> torch.Tensor:
        """`prepare` in one or two launches (bit-exact) if both axes are resized to float16; else the portable step."""
        passes = pil_passes(images.shape, (size, size), images.device)
        x = None
        if self.dt == torch.float16:
            x = self._resize.pil_cl(images, passes) if self._resize is not None else None
            x = self.detr_ops.prepare(images, passes) if x is None else x
        return super()._input(images, size) if x is None else x

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits and boxes as one float32 `[B, Q, classes + 4]` tensor (one graph output).

        The float32 heads' GEMMs run as TF32 when `tf32_heads` (the rest of the network is float16).
        """
        with fp16_accumulate(), tf32_matmul() if self.tf32_heads else contextlib.nullcontext():
            return torch.cat(self.net(x), dim=-1)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = None
        if self._graphs is not None and graph_replay_allowed():
            key = (x.device, x.dtype, tuple(x.shape))
            # Linux uses GraphCache's pre-capture and post-capture allocator cleanup.
            fresh = sys.platform != "linux" and key not in self._graphs.graphs
            if fresh:
                self._seen[key] = self._seen.pop(key, 0) + 1
                while len(self._seen) > _SEEN:
                    del self._seen[next(iter(self._seen))]
                if self._seen[key] == self._capture_at:  # the eager calls' cached blocks: not kept next to the pool
                    torch.cuda.empty_cache()
            out = self._graphs.run(key, x)
            if fresh and key in self._graphs.graphs:  # just captured: the capture warm-up's blocks
                self._seen.pop(key, None)
                torch.cuda.empty_cache()
        if out is None:
            out = self._eager(x)
        logits, boxes = out.split([self.classes, 4], dim=-1)
        return logits, boxes

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        if self._graphs is not None:
            self._graphs.release()
