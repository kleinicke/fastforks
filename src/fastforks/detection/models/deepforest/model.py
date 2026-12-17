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

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.upload import device_tensor
from fastforks.detection._ops import ops
from fastforks.detection._runner import Forward, Runner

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


class Portable(Runner):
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
        self.cells = [cell_anchors(s).to(ctx.device) for s in ANCHOR_SIZES]

    def _normalise(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` RGB (uint8 or `[0, 1]`) -> float32, minus the ImageNet mean over its std."""
        x = image.float().div(255) if image.dtype == torch.uint8 else image
        io = self.ctx.io
        mean = device_tensor(io.mean, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = device_tensor(io.std, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        return (x - mean) / std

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
        logits, deltas, sizes = self.net(x.to(self.ctx.torch_dtype))
        boxes, scores, labels = [], [], []
        for cell, cl, dl, hw in zip(self.cells, logits, deltas, sizes, strict=True):
            anchors = grid_anchors(cell, hw, (x.shape[-2], x.shape[-1]))
            s = cl[0].float().sigmoid().flatten()
            s, idx = s.topk(min(p.topk_candidates, s.numel()))
            keep = (s > score_threshold).nonzero()[:, 0]  # candidates above the threshold, best first
            s, idx = s[keep], idx[keep]
            a = idx // p.num_classes
            b = decode(dl[0].float()[a], anchors[a])
            boxes.append(clip(b, (rh, rw)))
            scores.append(s)
            labels.append(idx % p.num_classes)
        return self._finish(torch.cat(boxes), torch.cat(scores), torch.cat(labels), (h, w), (rh, rw))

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
        keep = (
            ops().batched_nms(boxes, scores, labels, p.nms_iou)[: p.max_detections]
            if boxes.numel()
            else boxes[:0, 0].long()
        )
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        # torchvision `resize_boxes`: float32 ratios of the sizes
        rh = torch.tensor(size[0], dtype=torch.float32, device=boxes.device) / torch.tensor(
            rsize[0], dtype=torch.float32, device=boxes.device
        )
        rw = torch.tensor(size[1], dtype=torch.float32, device=boxes.device) / torch.tensor(
            rsize[1], dtype=torch.float32, device=boxes.device
        )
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


RUNNERS = {"portable": Portable}
