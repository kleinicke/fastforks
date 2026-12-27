"""detectron2 Mask / Faster R-CNN (R50-FPN) runners: weights -> network, and the portable / kernels inference passes.

Both follow upstream `DefaultPredictor` + `GeneralizedRCNN.inference` (model-zoo `Base-RCNN-FPN.yaml` test settings):

- input: RGB -> BGR 0..255 (upstream takes uint8 images, so values are rounded), `ResizeShortestEdge` (PIL bilinear,
  reproduced bit-exactly in torch on every device: Pillow's fixed-point two-pass filter and pass order), minus the
  pixel mean, zero-padded to a multiple of `size_divisibility`
- ResNet + FPN (P2-P6, P6 = stride-2 subsampling of P5); RPN: shared head, anchors per level, the top
  `pre_nms_topk` per level decoded, clipped, empty boxes dropped, NMS across levels (per level id), `post_nms_topk`
- box head: ROIAlign (aligned, sampling ratio 0) on P2-P5 by box size, 2 FCs, class softmax; per-class boxes clipped,
  `score_threshold`, per-class NMS, `max_detections`
- mask head (mask variants): ROIAlign 14 x 14 on the detected boxes, the predicted class's 28 x 28 mask, sigmoid
- output: boxes scaled to the input size and clipped, empty ones dropped; masks pasted into the image
  (`grid_sample`) and thresholded at 0.5 (CPU: per box, CUDA: whole image in 1 GB chunks, as upstream)

Portable runs the convolutions and FCs in float16 on CUDA (channels-last; FrozenBatchNorm folded); ROIAlign, box
decoding, NMS and mask pasting stay float32 (box coordinates need float32). Kernels runs each conv
(ResNet, FPN, RPN, mask head) with its bias / residual / ReLU as one fused kernel (`cudnn_hacc`), ROIAlign on the
float16 maps in one launch (`detr_ops.roi_pool`, float32 math) and the box head on fused GEMMs. On Apple MLX
(`MlxPortable`) the network, ROIAlign (one Metal kernel over the levels) and the heads are `mlx_net`'s; the selection
between them (`_Select`: top-k, box decoding, NMS, mask pasting) is the same PyTorch code on the CPU.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import NUMPY_ARRAYS
from fastforks._core.layout import conv_layout
from fastforks._core.upload import device_tensor
from fastforks.detection._convs import Convs, FusedConvs, upsample2x
from fastforks.detection._ops import batched_nms, ops
from fastforks.detection._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, detr_ops
from fastforks.shared import mlx_wrap
from fastforks.shared.activations import linear_relu
from fastforks.shared.pil_resize import pil_passes, resize_rgb_levels

from .net import Rcnn, fold_frozen_bn
from .params import (
    BOX_WEIGHTS,
    CANONICAL_LEVEL,
    CANONICAL_SIZE,
    MASK_THRESHOLD,
    PASTE_LIMIT,
    PIXEL_MEAN_BGR,
    RPN_WEIGHTS,
    SCALE_CLAMP,
    Params,
    resized_size,
)

if TYPE_CHECKING:
    from types import ModuleType

    from fastforks.detection._runner import Context


def prepare(image: torch.Tensor, p: Params) -> tuple[torch.Tensor, tuple[int, int]]:
    """`[1, 3, H, W]` RGB uint8 or floats in `[0, 1]` -> padded float32 BGR and resized `(h, w)`."""
    size = resized_size(*image.shape[-2:], p.min_size, p.max_size)
    x = resize_rgb_levels(image, size)
    return normalise(x, p), size


def normalise(x: torch.Tensor, p: Params) -> torch.Tensor:
    """RGB `0..255` `[B, 3, h, w]` -> BGR minus the pixel mean, zero-padded to a multiple of `size_divisibility`."""
    x = x.flip(1) - device_tensor(PIXEL_MEAN_BGR, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    d = p.size_divisibility
    return F.pad(x, (0, -x.shape[-1] % d, 0, -x.shape[-2] % d))


def apply_deltas(deltas: torch.Tensor, boxes: torch.Tensor, weights: tuple[float, ...]) -> torch.Tensor:
    """detectron2 `Box2BoxTransform.apply_deltas`: `[R, K * 4]` deltas on `[R, 4]` boxes -> `[R, K * 4]` boxes."""
    deltas = deltas.float()
    boxes = boxes.to(deltas.dtype)
    widths, heights = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ctr_x, ctr_y = boxes[:, 0] + 0.5 * widths, boxes[:, 1] + 0.5 * heights
    wx, wy, ww, wh = weights
    dx, dy = deltas[:, 0::4] / wx, deltas[:, 1::4] / wy
    dw = torch.clamp(deltas[:, 2::4] / ww, max=SCALE_CLAMP)
    dh = torch.clamp(deltas[:, 3::4] / wh, max=SCALE_CLAMP)
    px, py = dx * widths[:, None] + ctr_x[:, None], dy * heights[:, None] + ctr_y[:, None]
    pw, ph = torch.exp(dw) * widths[:, None], torch.exp(dh) * heights[:, None]
    out = torch.stack((px - 0.5 * pw, py - 0.5 * ph, px + 0.5 * pw, py + 0.5 * ph), dim=-1)
    return out.reshape(deltas.shape)


def clip(boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """detectron2 `Boxes.clip` of `[R, 4]` boxes to `(h, w)`."""
    h, w = size
    x0, y0 = boxes[:, 0].clamp(min=0, max=w), boxes[:, 1].clamp(min=0, max=h)
    x1, y1 = boxes[:, 2].clamp(min=0, max=w), boxes[:, 3].clamp(min=0, max=h)
    return torch.stack((x0, y0, x1, y1), dim=-1)


def nonempty(boxes: torch.Tensor) -> torch.Tensor:
    """detectron2 `Boxes.nonempty` (threshold 0)."""
    return (boxes[:, 2] - boxes[:, 0] > 0) & (boxes[:, 3] - boxes[:, 1] > 0)


def cell_anchors(size: int, ratios: list[float]) -> torch.Tensor:
    """detectron2 `DefaultAnchorGenerator.generate_cell_anchors` for one size: `[len(ratios), 4]`."""
    out = []
    for ar in ratios:
        w = math.sqrt(size**2.0 / ar)
        h = ar * w
        out.append([-w / 2.0, -h / 2.0, w / 2.0, h / 2.0])
    return torch.tensor(out)


def grid_anchors(cell: torch.Tensor, hw: tuple[int, int], stride: int) -> torch.Tensor:
    """detectron2 `DefaultAnchorGenerator._grid_anchors` (offset 0) of one level: `[h * w * A, 4]`."""
    sy = torch.arange(0, hw[0] * stride, step=stride, dtype=torch.float32, device=cell.device)
    sx = torch.arange(0, hw[1] * stride, step=stride, dtype=torch.float32, device=cell.device)
    y, x = torch.meshgrid(sy, sx, indexing="ij")
    x, y = x.reshape(-1), y.reshape(-1)
    shifts = torch.stack((x, y, x, y), dim=1)
    return (shifts.view(-1, 1, 4) + cell.view(1, -1, 4)).reshape(-1, 4)


def box_levels(boxes: torch.Tensor, levels: int) -> torch.Tensor:
    """detectron2 `assign_boxes_to_levels`: the pyramid level (0: P2) each of `[R, 4]` boxes is pooled from."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    lvl = torch.floor(CANONICAL_LEVEL + torch.log2(torch.sqrt(area) / CANONICAL_SIZE + 1e-8))
    return lvl.clamp(min=2, max=1 + levels).to(torch.int64) - 2


def pool(feats: list[torch.Tensor], boxes: torch.Tensor, side: int, tv: ModuleType) -> torch.Tensor:
    """detectron2 `ROIPooler` (ROIAlignV2) over P2..P5 (float32 maps): `[R, 4]` boxes -> `[R, C, side, side]`."""
    rois = torch.cat([boxes.new_zeros(boxes.shape[0], 1), boxes], 1)
    lvl = box_levels(boxes, len(feats))
    out = feats[0].new_zeros(boxes.shape[0], feats[0].shape[1], side, side)
    # the boxes of each level in increasing order, as nonzero(lvl == i) gives them, with one host sync for all levels
    order = torch.argsort(lvl, stable=True)
    counts = (lvl[None] == torch.arange(len(feats), device=lvl.device)[:, None]).sum(1).tolist()
    for i, (f, inds) in enumerate(zip(feats, order.split(counts), strict=True)):
        r = rois[inds].to(f.dtype)
        out.index_put_((inds,), tv.roi_align(f, r, (side, side), 1.0 / 2 ** (i + 2), 0, aligned=True))
    return out


def _paste(
    masks: torch.Tensor, boxes: torch.Tensor, h: int, w: int, *, skip_empty: bool
) -> tuple[torch.Tensor, tuple[slice, ...]]:
    """detectron2 `_do_paste_mask`: `[N, 1, M, M]` probabilities into `[N, h', w']` (boxes' region if skip_empty)."""
    dev = masks.device
    if skip_empty:
        x0i, y0i = torch.clamp(boxes.min(dim=0).values.floor()[:2] - 1, min=0).to(dtype=torch.int32).tolist()
        x1i = int(torch.clamp(boxes[:, 2].max().ceil() + 1, max=w).to(dtype=torch.int32))
        y1i = int(torch.clamp(boxes[:, 3].max().ceil() + 1, max=h).to(dtype=torch.int32))
    else:
        x0i, y0i, x1i, y1i = 0, 0, w, h
    x0, y0, x1, y1 = torch.split(boxes, 1, dim=1)
    n = masks.shape[0]
    iy = torch.arange(y0i, y1i, device=dev, dtype=torch.float32) + 0.5
    ix = torch.arange(x0i, x1i, device=dev, dtype=torch.float32) + 0.5
    iy = (iy - y0) / (y1 - y0) * 2 - 1
    ix = (ix - x0) / (x1 - x0) * 2 - 1
    gx = ix[:, None, :].expand(n, iy.size(1), ix.size(1))
    gy = iy[:, :, None].expand(n, iy.size(1), ix.size(1))
    out = F.grid_sample(masks, torch.stack([gx, gy], dim=3).to(masks.dtype), align_corners=False)
    return out[:, 0], ((slice(y0i, y1i), slice(x0i, x1i)) if skip_empty else ())


# Two grid coordinates and one probability per pixel. Larger crops are processed in strips.
_CROP_PIXELS = 8 * 1024**2
_DENSE_PIXELS = 4 * 1024**2
_MAX_PADDING = 3  # fixed: bound a batch's padded area relative to the sum of its crop areas


def _paste_crops(masks: torch.Tensor, boxes: torch.Tensor, out: torch.Tensor) -> None:
    """Paste clipped boxes into a zeroed bool canvas, sampling batches of similarly sized regions.

    With align_corners=False and probabilities <= 1, any sample outside a box has less than half its
    weight on valid pixels. Keep one pixel of margin for roundoff. Compute the coordinate vectors in
    the original frame so the interpolation and the >= 0.5 tie break match the full-image paste.
    """
    _, h, w = out.shape
    regions = []
    for i, (left, top, right, bottom) in enumerate(boxes.tolist()):  # one sync for all crop limits
        x, y = max(0, math.floor(left) - 1), max(0, math.floor(top) - 1)
        regions.append((i, x, y, min(w, math.ceil(right) + 1) - x, min(h, math.ceil(bottom) + 1) - y))
    regions.sort(key=lambda r: r[3] * r[4], reverse=True)
    x0, y0, x1, y1 = boxes.split(1, dim=1)
    ix = (torch.arange(w, device=boxes.device, dtype=torch.float32) + 0.5 - x0) / (x1 - x0) * 2 - 1
    iy = (torch.arange(h, device=boxes.device, dtype=torch.float32) + 0.5 - y0) / (y1 - y0) * 2 - 1
    start = 0
    while start < len(regions):
        mw = mh = used = 0
        end = start
        while end < len(regions):
            _, _, _, width, height = regions[end]
            area = (end - start + 1) * max(mw, width) * max(mh, height)
            used += width * height
            if end > start and (area > _CROP_PIXELS or area > _MAX_PADDING * used):
                break
            mw, mh = max(mw, width), max(mh, height)
            end += 1
        # Shift a padded crop inwards at the right and bottom edges, never past the box.
        group = [(i, min(x, w - mw), min(y, h - mh)) for i, x, y, _, _ in regions[start:end]]
        gx = torch.stack([ix[i, x : x + mw] for i, x, _ in group])
        gy = torch.stack([iy[i, y : y + mh] for i, _, y in group])
        batch = torch.stack([masks[i] for i, _, _ in group])
        # A single large detection can exceed the batch budget. Sample it in horizontal strips.
        rows = max(1, _CROP_PIXELS // (len(group) * mw))
        for top in range(0, mh, rows):
            bottom = min(mh, top + rows)
            grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, top:bottom, None]), dim=3)
            active = F.grid_sample(batch, grid, align_corners=False)[:, 0] >= MASK_THRESHOLD
            for j, (i, x, y) in enumerate(group):
                out[i, y + top : y + bottom, x : x + mw].copy_(active[j])
            del grid, active
        start = end


def paste_masks(masks: torch.Tensor, boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """detectron2 `paste_masks_in_image` (threshold 0.5): `[N, 1, M, M]` -> `[N, h, w]` bool."""
    n, (h, w) = masks.shape[0], size
    cpu = boxes.device.type == "cpu"
    out = torch.zeros(n, h, w, device=boxes.device, dtype=torch.bool)
    if n == 0:
        return out
    if (
        boxes.is_cuda
        and masks.dtype == boxes.dtype == torch.float32
        and n * h * w >= _DENSE_PIXELS
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        _paste_crops(masks, boxes, out)
        return out
    chunks = n if cpu else math.ceil(n * h * w * 4 / PASTE_LIMIT)
    for inds in torch.chunk(torch.arange(n, device=boxes.device), chunks):
        m, region = _paste(masks[inds], boxes[inds], h, w, skip_empty=cpu)
        out[(inds, *region)] = m >= MASK_THRESHOLD
    return out


def features(net: Rcnn, x: torch.Tensor, cv: Convs) -> list[torch.Tensor]:
    """ResNet + FPN: the network input -> P2..P6 (detectron2 `FPN.forward`, `sum` fusion, `LastLevelMaxPool`)."""
    bu = net.backbone.bottom_up
    x = cv.max_pool(cv.conv_relu(bu.stem.conv1, x), 3, 2, 1)
    stages = []
    for stage in bu.stages():
        for b in stage:
            out = cv.conv_relu(b.conv2, cv.conv_relu(b.conv1, x))
            x = cv.conv_add_relu(b.conv3, out, x if b.shortcut is None else cv.conv(b.shortcut, x))
        stages.append(x)
    fpn = net.backbone.fpn()
    prev = cv.conv(fpn[-1][0], stages[-1])
    levels = [cv.conv(fpn[-1][1], prev)]
    for (lat, outc), f in zip(reversed(fpn[:-1]), reversed(stages[:-1]), strict=True):
        prev = cv.conv_add(lat, f, upsample2x(prev))
        levels.insert(0, cv.conv(outc, prev))
    levels.append(F.max_pool2d(levels[-1], kernel_size=1, stride=2, padding=0))
    return levels


class _Select(Runner):
    """What every backend does with the network's outputs: proposal and detection selection, the output (PyTorch)."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the anchors of one cell per level."""
        super().__init__(ctx)
        self.cells = [cell_anchors(s, ctx.params.aspect_ratios).to(ctx.device) for s in ctx.params.anchor_sizes]

    def _top_proposals(
        self, maps: list[tuple[torch.Tensor, torch.Tensor, tuple[int, int]]], size: tuple[int, int]
    ) -> torch.Tensor:
        """detectron2 `find_top_rpn_proposals` (inference, one image): `[R, 4]` boxes.

        `maps`: per level the objectness logits `[h * w * A]`, the anchor deltas `[h * w * A, 4]` (float32, in
        anchor order) and `(h, w)`.
        """
        p = self.ctx.params
        boxes, scores, lvls = [], [], []
        for i, (obj, dl, hw) in enumerate(maps):
            s, idx = obj.topk(min(p.pre_nms_topk, obj.numel()))
            anchors = grid_anchors(self.cells[i], hw, 2 ** (i + 2))
            boxes.append(apply_deltas(dl[idx], anchors[idx], RPN_WEIGHTS))
            scores.append(s)
            lvls.append(torch.full((s.numel(),), i, dtype=torch.int64, device=s.device))
        b, s, lv = torch.cat(boxes), torch.cat(scores), torch.cat(lvls)
        valid = torch.isfinite(b).all(dim=1) & torch.isfinite(s)
        if not bool(valid.all()):
            b, s, lv = b[valid], s[valid], lv[valid]
        b = clip(b, size)
        keep = nonempty(b)
        if not bool(keep.all()):
            b, s, lv = b[keep], s[keep], lv[keep]
        keep = batched_nms(b.float(), s, lv, p.rpn_nms)[: p.post_nms_topk]
        return b[keep]

    def _select(
        self,
        logits: torch.Tensor,
        deltas: torch.Tensor,
        proposals: torch.Tensor,
        size: tuple[int, int],
        threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """detectron2 `fast_rcnn_inference_single_image` on the box predictor's outputs: boxes, scores, classes."""
        p = self.ctx.params
        boxes = apply_deltas(deltas, proposals, BOX_WEIGHTS)
        scores = F.softmax(logits, dim=-1)
        valid = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores).all(dim=1)
        if not bool(valid.all()):
            boxes, scores = boxes[valid], scores[valid]
        scores = scores[:, :-1]
        boxes = clip(boxes.reshape(-1, 4), size).view(-1, boxes.shape[1] // 4, 4)
        mask = scores > threshold
        inds = mask.nonzero()
        boxes, scores = boxes[inds[:, 0], inds[:, 1]], scores[inds[:, 0], inds[:, 1]]  # as [mask], without two syncs
        keep = batched_nms(boxes.float(), scores, inds[:, 1], p.box_nms)[: p.max_detections]
        return boxes[keep], scores[keep], inds[keep, 1]

    @staticmethod
    def _output(  # noqa: PLR0913, PLR0917 - the detections and the two sizes
        boxes: torch.Tensor,
        scores: torch.Tensor,
        classes: torch.Tensor,
        probs: torch.Tensor | None,
        size: tuple[int, int],
        hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """detectron2 `detector_postprocess`: to the input size `hw`, clip, drop empty boxes, paste the masks."""
        h, w = hw
        boxes = boxes.clone()
        boxes[:, 0::2] *= w / size[1]
        boxes[:, 1::2] *= h / size[0]
        boxes = clip(boxes, (h, w))
        keep = nonempty(boxes).nonzero()[:, 0]  # one host sync for all outputs
        out = {"boxes": boxes[keep], "scores": scores[keep], "labels": classes[keep]}
        if probs is not None:
            out["masks"] = paste_masks(probs[keep], out["boxes"], (h, w))
        return out


class _Rcnn(_Select):
    """Inference shared by both PyTorch backends; `cv` and the float16 parts differ."""

    cv: Convs

    def __init__(self, ctx: Context) -> None:
        """Build the network (FrozenBatchNorm folded), convert it to the compute dtype on the device."""
        super().__init__(ctx)
        p: Params = ctx.params
        net = Rcnn(p)
        net.load_state_dict(fold_frozen_bn(ctx.state_dict(key="model", strip="", extra=NUMPY_ARRAYS)))
        net.eval()
        dt = ctx.torch_dtype
        mf = conv_layout(ctx.device)
        self.net = net.to(ctx.device, dt).to(memory_format=mf)
        self.predictor = net.roi_heads.box_predictor.float()  # float32 (the fast path)
        self.mf, self.dt = mf, dt

    def _input(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.dt).contiguous(memory_format=self.mf)

    def _network_input(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """`prepare` in the compute dtype and memory format, and the resized `(h, w)`."""
        x, size = prepare(image, self.ctx.params)
        return self._input(x), size

    def _rpn_maps(self, feats: list[torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The RPN head's objectness logits and anchor deltas (float32) of each level."""
        head = self.net.proposal_generator.rpn_head
        maps = []
        for f in feats:
            t = self.cv.conv_relu(head.conv, f)
            maps.append(
                (
                    Convs.conv(self.cv, head.objectness_logits, t).float(),
                    Convs.conv(self.cv, head.anchor_deltas, t).float(),
                )
            )
        return maps

    def _dense(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        """ResNet + FPN levels and the RPN head's maps of the network input (the part with a fixed shape)."""
        feats = features(self.net, x, self.cv)
        return feats, self._rpn_maps(feats)

    def _proposals(
        self,
        feats: list[torch.Tensor],
        size: tuple[int, int],
        maps: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """detectron2 `RPN.forward` + `find_top_rpn_proposals` (inference, one image): `[R, 4]` boxes."""
        flat = []
        for obj_map, dl_map in self._rpn_maps(feats) if maps is None else maps:
            h, w = obj_map.shape[-2:]
            obj = obj_map.permute(0, 2, 3, 1).flatten(1)[0]
            dl = dl_map.view(1, -1, 4, h, w).permute(0, 3, 4, 1, 2).flatten(1, -2)[0]
            flat.append((obj, dl, (h, w)))
        return self._top_proposals(flat, size)

    def _levels(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """P2..P5 for `_pool`: float32 NCHW once for both poolers (ROIAlign would copy channels-last maps per call)."""
        return [f.to(torch.float32, memory_format=torch.contiguous_format) for f in feats]

    def _pool(self, levels: list[torch.Tensor], boxes: torch.Tensor, side: int, *, channels_last: bool) -> torch.Tensor:  # noqa: ARG002 - a hint for `Kernels`
        """`pool`: `[R, C, side, side]`; `channels_last`: the format the next layer reads."""
        return pool(levels, boxes, side, ops())

    def _box_head(self, x: torch.Tensor) -> torch.Tensor:
        bh = self.net.roi_heads.box_head
        x = linear_relu(bh.fc1, x.flatten(1).to(self.dt))
        return linear_relu(bh.fc2, x).float()

    def _detections(
        self, levels: list[torch.Tensor], proposals: torch.Tensor, size: tuple[int, int], threshold: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """detectron2 box head + `fast_rcnn_inference_single_image`: boxes, scores, classes (resized image)."""
        p = self.ctx.params
        x = self._box_head(self._pool(levels, proposals, p.box_pool, channels_last=False))
        return self._select(self.predictor.cls_score(x), self.predictor.bbox_pred(x), proposals, size, threshold)

    def _masks(self, levels: list[torch.Tensor], boxes: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        """detectron2 mask head + `mask_rcnn_inference`: `[N, 1, 28, 28]` probabilities of the predicted classes."""
        mh = self.net.roi_heads.mask_head
        if mh is None:
            msg = f"{self.ctx.variant.ref} has no mask head"
            raise RuntimeError(msg)
        if boxes.shape[0] == 0:  # no detections: nothing to run
            side = 2 * self.ctx.params.mask_pool
            return levels[0].new_zeros(0, 1, side, side)
        x = self._input(self._pool(levels, boxes, self.ctx.params.mask_pool, channels_last=True))
        for c in mh.convs():
            x = self.cv.conv_relu(c, x)
        x = self.cv.deconv_relu(mh.deconv, x)
        logits = Convs.conv(self.cv, mh.predictor, x).float()
        return logits[torch.arange(logits.shape[0], device=logits.device), classes][:, None].sigmoid()

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """detectron2 `DefaultPredictor` on one image."""
        h, w = image.shape[-2:]
        x, size = self._network_input(image)
        feats, maps = self._dense(x)
        levels = self._levels(feats[:4])
        boxes, scores, classes = self._detections(levels, self._proposals(feats, size, maps), size, score_threshold)
        probs = self._masks(levels, boxes, classes) if self.ctx.params.mask else None
        return self._output(boxes, scores, classes, probs, size, (h, w))


class Portable(_Rcnn):
    """Plain PyTorch + torchvision operators; float16 convs / FCs on CUDA."""

    uint8_input = True

    def __init__(self, ctx: Context) -> None:
        """Build the network, import torchvision's operators."""
        super().__init__(ctx)
        ops()
        self.cv = Convs()

    def module(self) -> torch.nn.Module:
        """ResNet + FPN: RGB `[B, 3, h, w]` in `[0, 1]` at the network size (no resize) -> `p2` .. `p6`.

        Normalised and padded inside, as the model call does after its resize.
        """
        p = self.ctx.params
        return Forward(
            self.net,
            lambda net, x: tuple(features(net, self._input(normalise(x.mul(255).round(), p)), self.cv)),
            output_names=("p2", "p3", "p4", "p5", "p6"),
        )


class Kernels(_Rcnn):
    """Fused conv + ReLU (+ residual) (`cudnn_hacc`) and GEMMs."""

    replays = False  # no CUDA graphs

    def __init__(self, ctx: Context) -> None:
        """Build the network, load `cudnn_hacc` and `fvm_conv`."""
        super().__init__(ctx)
        self.cv = FusedConvs(cudnn_hacc.load(ctx.device), ctx.device)
        if (mask := self.net.roi_heads.mask_head) is not None:
            cudnn_hacc.fuse_deconv(mask.deconv)
        self._resize = None  # `torch_resize` where the card lists it: the input in one launch, from uint8 images
        if "torch_resize" in ctx.card.kernel_libs_on(ctx.device):
            from fastforks.kernels import torch_resize  # noqa: PLC0415 - optional kernel library

            self._resize = torch_resize
            self.uint8_input = True  # ty: ignore[invalid-attribute-access] - this instance: no float32 image copy

    def _levels(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """The float16 channels-last maps themselves, which `detr_ops.roi_pool` reads."""
        return feats if all(f.dtype == torch.float16 and f.stride(1) == 1 for f in feats) else super()._levels(feats)

    def _pool(self, levels: list[torch.Tensor], boxes: torch.Tensor, side: int, *, channels_last: bool) -> torch.Tensor:
        """All boxes over the four levels in one launch, in float16."""
        if levels[0].dtype != torch.float16:
            return super()._pool(levels, boxes, side, channels_last=channels_last)
        return detr_ops.roi_pool(levels, boxes, box_levels(boxes, len(levels)), side, channels_last=channels_last)

    def _network_input(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """As portable (bit-exact) from `detr_ops.prepare`'s resize when both axes are resized in float16.

        `prepare` returns the Pillow-rounded integers / 255 in float16; `* 255` and rounding recover them exactly.
        With `torch_resize`: resize, BGR, minus the mean into the zero-padded input in one launch from uint8.
        """
        p = self.ctx.params
        size = resized_size(*image.shape[-2:], p.min_size, p.max_size)
        h, w, d = *size, p.size_divisibility
        mean = device_tensor(PIXEL_MEAN_BGR, device=image.device, dtype=torch.float32)
        shape = (image.shape[0], 3, h - h % -d, w - w % -d)
        if self.dt == torch.float16 and self._resize is not None:
            out = torch.empty(shape, device=image.device, dtype=self.dt, memory_format=self.mf).zero_()
            passes = pil_passes(image.shape, size, image.device)
            if self._resize.pil_cl(image.contiguous(), passes, minus_bgr=mean, out=out) is not None:
                return out, size
        image = image.div(255) if image.dtype == torch.uint8 else image  # as `to_rgb_batch` (float32 division)
        x = None
        if self.dt == torch.float16:
            x = detr_ops.prepare(image.contiguous(), pil_passes(image.shape, size, image.device))
        if x is None:
            return super()._network_input(image)
        out = torch.empty(shape, device=x.device, dtype=self.dt, memory_format=self.mf).zero_()
        torch.sub(x.flip(1).mul_(255).round_(), mean.view(1, 3, 1, 1), out=out[:, :, :h, :w])
        return out, size


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_dense",))}
