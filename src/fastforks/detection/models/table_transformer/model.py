"""Table Transformer (TATR) runner: weights -> network, and the portable inference pass.

Follows the official repo's `src/inference.py` (`detection_transform` / `structure_transform`, `outputs_to_objects`):

- input: longest edge `resize_max` (800 for detection, 1000 for structure: `MaxResize`, PIL `Image.resize` with its
  default bicubic filter, `int(round(scale * side))`, reproduced bit-exactly in torch on every device), ImageNet mean /
  std; images are enlarged as well as reduced
- ResNet-18 (FrozenBatchNorm folded) -> 1x1 projection -> sine position embedding -> 6 encoder and 6 decoder layers
  (pre-norm, position added to queries / keys only, a final norm after each stack) over the learned queries (15 for
  detection, 125 for structure) -> class logits and sigmoid boxes
- `outputs_to_objects`: softmax, the best of all classes including "no object" per query (a query whose best class is
  "no object" is dropped), boxes centre / size -> corners times the input size (not clipped), then `score_threshold`
  (the reference's per-class threshold is 0.5) and `max_detections` apply. Labels index the variant's label set.

Portable runs the backbone and transformer in float16 on CUDA; the heads, softmax and box decoding stay float32.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import torch

from fastforks._core.half import fp16_accumulate
from fastforks._core.upload import device_tensor
from fastforks.detection._convs import FusedConvs, resnet_stage
from fastforks.detection._runner import Forward, Runner, rank_kept
from fastforks.kernels import cudnn_hacc, pil_resample
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.pil_resize import pil_bicubic, pil_bicubic_cuda

from .net import TableTransformer, fold_frozen_bn
from .params import Params, resized_size

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


def prepare(image: torch.Tensor, p: Params) -> torch.Tensor:
    """`[1, 3, H, W]` RGB uint8 or floats in `[0, 1]` -> the resized network input in `[0, 1]` (float32)."""
    size = resized_size(*image.shape[-2:], p.resize_max)
    levels = image if image.dtype == torch.uint8 else image.mul(255).round_()
    x = levels.float() if size == tuple(image.shape[-2:]) else pil_bicubic(levels, size)
    return x / 255


class Portable(Runner):
    """Plain PyTorch; float16 backbone and transformer on CUDA."""

    uint8_input = True
    tune_portable_graphs = True

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network (FrozenBatchNorm folded), convert it to the compute dtype on the device."""
        super().__init__(ctx)
        net = TableTransformer(ctx.params)
        net.load_state_dict(fold_frozen_bn(ctx.state_dict(key=None, strip="")))
        net.eval()
        self.mf = torch.channels_last if ctx.device.type == "cuda" else torch.contiguous_format
        self.dt = ctx.torch_dtype
        self.net = net.to(ctx.device, self.dt).to(memory_format=self.mf)
        self.net.class_embed.float()
        self.net.bbox_embed.float()
        self.graphs: SmallShapeGraphs[tuple[torch.Tensor, torch.Tensor]] | None = None
        if sys.platform == "linux" and ctx.device.type == "cuda" and ctx.params.cuda_graphs:
            # Only the dense network has static outputs. A new page aspect ratio can change its input size.
            self.graphs = SmallShapeGraphs(
                self._network, pixels=ctx.params.resize_max**2, one_shape=True, capture_warmup=False
            )

    def release_graphs(self) -> None:
        """Release the graph for the last network size and its private pool."""
        if self.graphs is not None:
            self.graphs.release()

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        """RGB `[B, 3, h, w]` in `[0, 1]` -> minus the ImageNet mean over its std."""
        io = self.ctx.io
        mean = device_tensor(io.mean, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = device_tensor(io.std, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        return (x - mean) / std

    def module(self) -> torch.nn.Module:
        """The network: RGB `[B, 3, h, w]` in `[0, 1]` at the network size (no resize).

        Returns the class logits `[B, Q, classes + 1]` (the last is "no object") and the boxes `[B, Q, 4]` (centre x /
        y, width, height; 0..1).
        """
        return Forward(
            self.net,
            lambda net, x: net(self._normalise(x.mul(255).round() / 255).to(self.dt)),
            output_names=("logits", "boxes"),
            query_scores=lambda logits: logits.softmax(-1)[..., :-1].amax(-1),
        )

    def _network(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x)

    def _input(self, image: torch.Tensor) -> torch.Tensor:
        return self._normalise(prepare(image, self.ctx.params)).to(self.dt).contiguous(memory_format=self.mf)

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """The reference's `outputs_to_objects` on one image."""
        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        x = self._input(image)
        logits, boxes = self._network(x) if self.graphs is None or torch.compiler.is_compiling() else self.graphs(x)
        scores, labels = logits.float().softmax(-1)[0].max(-1)
        cx, cy, bw, bh = boxes[0].float().unbind(-1)
        boxes = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * device_tensor(
            [w, h, w, h], device=boxes.device, dtype=torch.float32
        )
        keep = (labels != p.num_classes) & (scores >= score_threshold)  # the last class is "no object"
        scores, order = rank_kept(scores, keep, p.max_detections)
        return {"boxes": boxes[order], "scores": scores, "labels": labels[order]}


class Kernels(Portable):
    """Bicubic CUDA resize, fused ResNet-18 and half-accumulate transformer with float32 output heads."""

    module = Runner.module
    dtypes = ("float16",)

    def __init__(self, ctx: Context) -> None:
        """Build the folded network and prepare the CUDA resize and convolution engines."""
        super().__init__(ctx)
        self.cv = FusedConvs(cudnn_hacc.load(ctx.device), ctx.device)
        pil_resample.load(ctx.device)
        self.mean = device_tensor(ctx.io.mean, device=ctx.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = device_tensor(ctx.io.std, device=ctx.device, dtype=torch.float32).view(1, 3, 1, 1)

    def _input(self, image: torch.Tensor) -> torch.Tensor:
        size = resized_size(*image.shape[-2:], self.ctx.params.resize_max)
        levels = image if image.dtype == torch.uint8 else image.mul(255).round_().to(torch.uint8)
        x = pil_bicubic_cuda(levels, size)
        return x.div_(255).sub_(self.mean).div_(self.std).to(self.dt, memory_format=self.mf)

    def _network(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bb, cv = self.net.backbone, self.cv
        x = cv.max_pool(cv.conv_relu(bb.conv1, x), 3, 2, 1)
        for layer in (bb.layer1, bb.layer2, bb.layer3, bb.layer4):
            x = resnet_stage(layer, x, cv)
        with fp16_accumulate():
            return self.net.head(cv.conv(self.net.input_proj, x))


RUNNERS = {"portable": Portable, "kernels": Kernels}
