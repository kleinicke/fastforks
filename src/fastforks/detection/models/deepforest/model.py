"""DeepForest runners: image -> boxes, scores and labels (torchvision `RetinaNet` as DeepForest's `predict_image`).

Follows `RetinaNetHub` (torchvision `retinanet_resnet50_fpn`'s network and `GeneralizedRCNNTransform`, DeepForest's
`nms_thresh` / `detections_per_img` / `topk_candidates`) on one image:

- input: RGB in `[0, 1]` (DeepForest divides the 0..255 image by 255), minus the ImageNet mean over its std, then
  resized bilinearly (no antialiasing, `recompute_scale_factor`) by `min(min_size / short side, max_size / long
  side)` and zero-padded to a multiple of 32. Small images are enlarged
- network: ResNet-50, FPN P3 .. P7, shared heads; 9 anchors per cell (3 sizes x 3 aspect ratios), the anchor strides
  are the padded size over each map's size (integer division, as torchvision: P7 is not exactly stride 128)
- postprocess: per level the scores `sigmoid(logit) > score_threshold`, the best `topk_candidates`, decoded with
  weights (1, 1, 1, 1), clipped to the resized image; then class-wise NMS (`nms_iou`, torchvision's `batched_nms`),
  the best `max_detections`, and the boxes scaled back to the input size (not clipped again, as upstream)

Portable runs the network in float16 on CUDA, the scores, anchors, boxes and NMS in float32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.upload import device_tensor
from fastforks.detection._convs import FusedConvs, resnet_stage
from fastforks.detection._ops import cuda_nms, ops
from fastforks.detection._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc
from fastforks.shared.cuda_graphs import TunableImageStage

from .net import RetinaNet, convert
from .params import ANCHOR_SIZES, ASPECT_RATIOS, BOX_CLIP, DIVISIBLE, Params, resize_scale

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


def cell_anchors(sizes: tuple[int, ...]) -> torch.Tensor:
    """Torchvision `AnchorGenerator.generate_anchors` of one level: `[9, 4]`, float32 on the CPU."""
    scales = torch.as_tensor(sizes, dtype=torch.float32)
    ratios = torch.as_tensor(ASPECT_RATIOS, dtype=torch.float32)
    h_ratios = torch.sqrt(ratios)
    w_ratios = 1 / h_ratios
    ws = (w_ratios[:, None] * scales[None, :]).view(-1)
    hs = (h_ratios[:, None] * scales[None, :]).view(-1)
    return (torch.stack([-ws, -hs, ws, hs], dim=1) / 2).round()


def grid_anchors(cell: torch.Tensor, hw: tuple[int, int], image: tuple[int, int]) -> torch.Tensor:
    """Torchvision `AnchorGenerator.grid_anchors` of one level (map `hw`, padded `image`): `[H * W * 9, 4]`."""
    sy = torch.arange(0, hw[0], dtype=torch.int32, device=cell.device) * (image[0] // hw[0])
    sx = torch.arange(0, hw[1], dtype=torch.int32, device=cell.device) * (image[1] // hw[1])
    y, x = torch.meshgrid(sy, sx, indexing="ij")
    x, y = x.reshape(-1), y.reshape(-1)
    shifts = torch.stack((x, y, x, y), dim=1)
    return (shifts.view(-1, 1, 4) + cell.view(1, -1, 4)).reshape(-1, 4)


def decode(deltas: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Torchvision `BoxCoder.decode_single` (weights 1): float32 `[R, 4]` deltas on `[R, 4]` anchors -> boxes."""
    widths, heights = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ctr_x, ctr_y = boxes[:, 0] + 0.5 * widths, boxes[:, 1] + 0.5 * heights
    dx, dy = deltas[:, 0], deltas[:, 1]
    dw, dh = deltas[:, 2].clamp(max=BOX_CLIP), deltas[:, 3].clamp(max=BOX_CLIP)
    px, py = dx * widths + ctr_x, dy * heights + ctr_y
    pw, ph = torch.exp(dw) * widths, torch.exp(dh) * heights
    return torch.stack((px - 0.5 * pw, py - 0.5 * ph, px + 0.5 * pw, py + 0.5 * ph), dim=1)


def candidates(
    pyramid: _Pyramid,
    cells: list[torch.Tensor],
    padded_size: tuple[int, int],
    topk_candidates: int,
    score_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode only retained anchors, with one score filter across all pyramid levels."""
    logits, deltas, sizes = pyramid
    num_classes = logits[0].shape[-1]
    # Keep the per-level top-k order, including ties. Compact the candidates once
    # across the pyramid, so CUDA only has to report one variable-length result.
    scores, labels, anchors, offsets = [], [], [], []
    for cell, cl, dl, hw in zip(cells, logits, deltas, sizes, strict=True):
        grid = grid_anchors(cell, hw, padded_size)
        s = cl[0].float().sigmoid().flatten()
        s, idx = s.topk(min(topk_candidates, s.numel()))
        a = idx // num_classes
        scores.append(s)
        labels.append(idx % num_classes)
        anchors.append(grid[a])
        offsets.append(dl[0, a])
    score = torch.cat(scores)
    keep = (score > score_threshold).nonzero()[:, 0]
    boxes = decode(torch.cat(offsets)[keep].float(), torch.cat(anchors)[keep])
    return boxes, score[keep], torch.cat(labels)[keep]


_Pyramid = tuple[list[torch.Tensor], list[torch.Tensor], list[tuple[int, int]]]


class Portable(TunableImageStage[_Pyramid], Runner):
    """Plain PyTorch: float16 network on CUDA, float32 scores, boxes and NMS."""

    dtypes = ("float32", "float16")
    Params = Params
    uint8_input = True

    def __init__(self, ctx: Context) -> None:
        """Build the network with the checkpoint (BatchNorm folded) on the device."""
        super().__init__(ctx)
        net = RetinaNet(ctx.params)
        with ctx.checkpoint_build() as apply_state:
            apply_state(net, convert(ctx.state_dict(key=None, strip="")))
        self.net = net.eval().to(ctx.device, ctx.torch_dtype)
        io = ctx.io
        self.mean = device_tensor(io.mean, device=ctx.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = device_tensor(io.std, device=ctx.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.cells = [cell_anchors(s).to(ctx.device) for s in ANCHOR_SIZES]

    _max_graph_pixels = 1344**2  # 1333-pixel long edge padded to a multiple of 32

    def _forward_crop(self, image: torch.Tensor) -> _Pyramid:
        return self.net(image)

    def _normalise(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` RGB (uint8 or `[0, 1]`) -> float32, minus the ImageNet mean over its std."""
        x = image.float().div(255) if image.dtype == torch.uint8 else image
        return (x - self.mean) / self.std

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """DeepForest's `predict_image` on one image."""
        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        x = F.interpolate(
            self._normalise(image),
            scale_factor=resize_scale(h, w, p),
            mode="bilinear",
            recompute_scale_factor=True,
            align_corners=False,
        )
        rh, rw = x.shape[-2:]
        x = F.pad(x, (0, -rw % DIVISIBLE, 0, -rh % DIVISIBLE))
        pyramid = self._net(x.to(self.ctx.torch_dtype))
        boxes, scores, labels = candidates(
            pyramid, self.cells, (x.shape[-2], x.shape[-1]), p.topk_candidates, score_threshold
        )
        return self._finish(clip(boxes, (rh, rw)), scores, labels, (h, w), (rh, rw))

    def _finish(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        size: tuple[int, int],
        rsize: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Class-wise NMS, the best `max_detections`, boxes back to the input size `size` (resized: `rsize`)."""
        p: Params = self.ctx.params
        if boxes.is_cuda and p.num_classes == 1:
            keep = cuda_nms(boxes, scores, p.nms_iou)[: p.max_detections]
        else:
            keep = ops().batched_nms(boxes, scores, labels, p.nms_iou)[: p.max_detections]
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        # torchvision `resize_boxes`: float32 ratios of the sizes
        scale = device_tensor([size, rsize], dtype=torch.float32, device=boxes.device)
        rh, rw = (scale[0] / scale[1]).unbind()
        x0, y0, x1, y1 = boxes.unbind(1)
        return {"boxes": torch.stack((x0 * rw, y0 * rh, x1 * rw, y1 * rh), dim=1), "scores": scores, "labels": labels}

    def module(self) -> torch.nn.Module:
        """The network: RGB `[B, 3, H, W]` in `[0, 1]`, H and W multiples of 32 (no resize, no padding).

        Returns the class logits `[B, N, K]` and box deltas `[B, N, 4]` of all anchors (levels P3 .. P7 in turn, the 9
        anchors of a cell consecutive; N = 9 x the cells of the five maps), as float32.
        """

        def fn(net: RetinaNet, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits, deltas, _ = net(self._normalise(x).to(self.ctx.torch_dtype))
            return torch.cat(logits, 1).float(), torch.cat(deltas, 1).float()

        return Forward(self.net, fn, output_names=("logits", "deltas"))


def clip(boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Torchvision `clip_boxes_to_image` of `[R, 4]` boxes to `(h, w)`."""
    h, w = size
    return torch.stack(
        (boxes[:, 0].clamp(0, w), boxes[:, 1].clamp(0, h), boxes[:, 2].clamp(0, w), boxes[:, 3].clamp(0, h)), dim=1
    )


class Kernels(Portable):
    """ResNet-50 with fused residuals and channels-last RetinaNet convolutions."""

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Load the folded network and its CUDA convolution engines."""
        super().__init__(ctx)
        self.net.to(memory_format=torch.channels_last)
        self.cv = FusedConvs(cudnn_hacc.load(ctx.device), ctx.device)
        cudnn_hacc.route_convs(self.net.backbone.fpn.modules())

    def _head(self, x: torch.Tensor, blocks: torch.nn.Sequential, out: torch.nn.Conv2d, k: int) -> torch.Tensor:
        for block in blocks:
            x = self.cv.conv_relu(cast("torch.nn.Conv2d", block.get_submodule("0")), x)
        y = self.cv.conv(out, x)
        return y.permute(0, 2, 3, 1).reshape(y.shape[0], -1, k)

    def _forward_crop(self, image: torch.Tensor) -> _Pyramid:
        body, cv = self.net.backbone.body, self.cv
        x = cv.max_pool(cv.conv_relu(body.conv1, image.contiguous(memory_format=torch.channels_last)), 3, 2, 1)
        c3 = resnet_stage(body.layer2, resnet_stage(body.layer1, x, cv), cv)
        del x
        c4 = resnet_stage(body.layer3, c3, cv)
        feats = self.net.backbone.fpn([c3, c4, resnet_stage(body.layer4, c4, cv)])
        del c3, c4
        head = self.net.head
        cls, reg = head.classification_head, head.regression_head
        return (
            [self._head(f, cls.conv, cast("torch.nn.Conv2d", cls.cls_logits), head.num_classes) for f in feats],
            [self._head(f, reg.conv, cast("torch.nn.Conv2d", reg.bbox_reg), 4) for f in feats],
            [(f.shape[-2], f.shape[-1]) for f in feats],
        )


RUNNERS = {"portable": Portable, "kernels": Kernels}
