"""DETR (ResNet-50 / 101) runner: weights -> network, and the portable inference pass.

Follows the official repo's COCO evaluation (`main.py --eval`, batch size 1, so no padding):

- input: shortest edge 800, longest at most 1333 (`RandomResize([800], max_size=1333)`: PIL bilinear on the uint8
  image, reproduced bit-exactly in torch on every device), ImageNet mean / std
- ResNet (FrozenBatchNorm folded) -> 1x1 projection -> sine position embedding -> 6 encoder and 6 decoder layers
  (post-norm, position added to queries / keys only) over 100 learned queries -> class logits and sigmoid boxes
- `PostProcess`: softmax, best of the 91 class ids per query, boxes centre / size -> corners times the input size.
  Queries whose best class is one of the 11 unused COCO ids ("N/A") are dropped (COCO evaluation ignores them), the
  others are mapped to the 80 contiguous `coco-80` labels, then `score_threshold` and `max_detections` apply.

Portable runs the backbone and transformer in float16 on CUDA (channels-last); the heads, softmax and box decoding
stay float32. Kernels runs the dense ResNet convs as `fvm_conv` implicit GEMMs with bias / residual / ReLU in the
epilogue (the 3-channel stem as a `cudnn_hacc` conv) and the transformer GEMMs with fp16 accumulation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.half import fp16_accumulate
from fastforks._core.mlx_cast import keep_float32
from fastforks._core.upload import device_tensor
from fastforks.detection._convs import Convs, FusedConvs
from fastforks.detection._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, detr_ops
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.pil_resize import pil_bilinear, pil_passes

from .net import Detr, fold_frozen_bn
from .params import MEAN, STD, Params, class_ids, resized_size

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


def class_map(num_ids: int) -> torch.Tensor:
    """COCO category id (index) -> `coco-80` label, -1 for the unused ids and the padding id 0 (and ids above 90)."""
    return torch.from_numpy(class_ids(num_ids))


def prepare(image: torch.Tensor, p: Params) -> torch.Tensor:
    """`[1, 3, H, W]` RGB in `[0, 1]` -> the normalised, resized network input (float32)."""
    size = resized_size(*image.shape[-2:], p.min_size, p.max_size)
    x = image.mul(255).round_()
    if size != tuple(image.shape[-2:]):
        x = pil_bilinear(x, size)
    return normalise(x / 255)


def normalise(x: torch.Tensor) -> torch.Tensor:
    """RGB `[B, 3, h, w]` in `[0, 1]` -> minus the ImageNet mean over its std."""
    mean = device_tensor(MEAN, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / device_tensor(STD, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)


class Portable(Runner):
    """Plain PyTorch; float16 backbone and transformer on CUDA."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network (FrozenBatchNorm folded), convert it to the compute dtype on the device."""
        super().__init__(ctx)
        net = Detr(ctx.params)
        net.load_state_dict(fold_frozen_bn(ctx.state_dict(key="model", strip="")))
        net.eval()
        self.mf = torch.channels_last if ctx.device.type == "cuda" else torch.contiguous_format
        self.dt = ctx.torch_dtype
        self.net = net.to(ctx.device, self.dt).to(memory_format=self.mf)
        self.net.class_embed.float()
        self.net.bbox_embed.float()
        if mlx_wrap.twin_dtype() == "float16":  # the twin of a float16 MLX replay: the same heads stay float32
            keep_float32(self.net.class_embed, self.net.bbox_embed)
        self.ids = class_map(ctx.params.num_classes).to(ctx.device)

    def _logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x.to(self.dt).contiguous(memory_format=self.mf))

    def module(self) -> torch.nn.Module:
        """The network: RGB `[B, 3, h, w]` in `[0, 1]` at the network size (no resize).

        Returns the class logits `[B, 100, 92]` (the last is "no object") and the boxes `[B, 100, 4]` (centre x / y,
        width, height; 0..1).
        """
        return Forward(
            self.net,
            lambda net, x: net(normalise(x.mul(255).round() / 255).to(self.dt)),
            output_names=("logits", "boxes"),
            query_scores=lambda logits: logits.softmax(-1)[..., :-1].amax(-1),
        )

    def _input(self, image: torch.Tensor) -> torch.Tensor:
        return prepare(image, self.ctx.params)

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """Official `PostProcess` on one image, with the `coco-80` label mapping."""
        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        logits, boxes = self._logits(self._input(image))
        scores, ids = logits.float().softmax(-1)[0, :, :-1].max(-1)
        cx, cy, bw, bh = boxes[0].float().unbind(-1)
        boxes = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * device_tensor(
            [w, h, w, h], device=boxes.device, dtype=boxes.dtype
        )
        labels = self.ids[ids]
        keep = (labels >= 0) & (scores >= score_threshold)
        scores, order = scores[keep].sort(descending=True)
        order = order[: p.max_detections]
        scores = scores[: p.max_detections]
        return {"boxes": boxes[keep][order], "scores": scores, "labels": labels[keep][order]}


def features(net: Detr, x: torch.Tensor, cv: Convs) -> torch.Tensor:
    """`net.input_proj(net.backbone(x))` with the convs run by `cv`."""
    bb = net.backbone
    x = cv.max_pool(cv.conv_relu(bb.conv1, x), 3, 2, 1)
    for layer in (bb.layer1, bb.layer2, bb.layer3, bb.layer4):
        for b in layer:
            out = cv.conv_relu(b.conv2, cv.conv_relu(b.conv1, x))
            x = cv.conv_add_relu(b.conv3, out, x if b.downsample is None else cv.conv(b.downsample[0], x))
    return cv.conv(net.input_proj, x)


# ~430 kernels per image, launch bound at the network sizes (shortest edge 800, at most 1333 x 800 = 1.07 MP; RTX 5060
# Ti, Windows, fp16, ms per image, eager -> graph: 480 x 640 photo r50 13.0 -> 8.7, r101 15.0 -> 11.7, 1080p r50
# 13.6 -> 11.0; up to +250 MB reserved)
_GRAPH_PIXELS = 1_100_000  # fixed: batch x H x W, a speed threshold (not the architecture)


class Kernels(Portable):
    """`fvm_conv` convs with fused bias / residual / ReLU, the stem on `cudnn_hacc`, fp16-accumulate GEMMs.

    A repeated network input shape up to `_GRAPH_PIXELS` replays the network from a CUDA graph
    (`fastforks.shared.cuda_graphs`); resizing and the post-processing stay eager.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the network, load `cudnn_hacc` and `fvm_conv`, with a CUDA graph cache for the network."""
        super().__init__(ctx)
        self.cv = FusedConvs(cudnn_hacc.load(ctx.device), ctx.device)
        self.graphs = SmallShapeGraphs(
            self._network,
            pixels=_GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
            capture_warmup=cudnn_hacc.BUILD_AFTER > 0,
        )
        self._resize = None  # `torch_resize` where the card lists it: the input in one launch, from uint8 images
        if "torch_resize" in ctx.card.kernel_libs_on(ctx.device):
            from fastforks.kernels import torch_resize  # noqa: PLC0415 - optional kernel library

            self._resize = torch_resize
            self.uint8_input = True  # ty: ignore[invalid-attribute-access] - this instance: no float32 image copy
            std = torch.tensor(STD, device=ctx.device, dtype=torch.float32)
            self._affine = torch.cat((1 / std, -torch.tensor(MEAN, device=ctx.device, dtype=torch.float32) / std))

    def _input(self, image: torch.Tensor) -> torch.Tensor:
        """`prepare` in three launches (one with `torch_resize`) when both axes are resized to float16; else portable.

        `detr_ops.prepare` (round, Pillow's two passes, / 255 to float16 channels-last), then one normalising launch
        (float32 math).
        """
        p: Params = self.ctx.params
        size = resized_size(*image.shape[-2:], p.min_size, p.max_size)
        x = None
        if self.dt == torch.float16 and self._resize is not None:
            passes = pil_passes(image.shape, size, image.device)
            x = self._resize.pil_cl(image.contiguous(), passes, affine=self._affine)
            if x is not None:
                return x
        image = image.div(255) if image.dtype == torch.uint8 else image  # as `to_rgb_batch` (float32 division)
        if self.dt == torch.float16:
            x = detr_ops.prepare(image.contiguous(), pil_passes(image.shape, size, image.device))
        if x is None:
            return super()._input(image)
        std = device_tensor(STD, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        mean = device_tensor(MEAN, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        return torch.addcmul(-mean / std, x, 1 / std, out=torch.empty_like(x))

    def _network(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with fp16_accumulate():
            return self.net.head(features(self.net, x.to(self.dt).contiguous(memory_format=self.mf), self.cv))

    def _logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.graphs(x)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self.graphs.release()


def _network(ctx: Context) -> Detr:
    """The network with the checkpoint (FrozenBatchNorm folded): float32, CPU."""
    net = Detr(ctx.params)
    net.load_state_dict(fold_frozen_bn(ctx.state_dict(key="model", strip="")))
    return net.eval()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, cache_mb=1024)}
