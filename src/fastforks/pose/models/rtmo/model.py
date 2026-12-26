"""RTMO runners: one image -> the people in it with their keypoints (mmpose `inference_bottomup`), no person boxes.

- letterbox (`BottomupResize`, `resize_mode="fit"`): the image scaled by `r = min(S / W, S / H)` into the centre of
  the square `S x S` network input, grey (114) around it; output pixel `(u, v)` samples
  `((u, v) - S / 2) / r + (W, H) / 2` bilinearly, the way OpenCV `warpAffine` does: source coordinates in 1/32 px
  (columns: offset and step rounded to 1/1024 one by one, rows: together), pixels outside the image count as 114
  and blend in at the border, the result rounded to uint8. The network reads the 0..255 values unnormalised
- network (`net.RTMO`): per grid cell of the stride-16 and stride-32 maps a person logit, a box, keypoint visibility
  logits and a pose vector
- people (`RTMOHead.predict`): cells with a person score above `score_threshold`, best first, greedy NMS on their
  boxes (`nms_iou`); their keypoints from the pose vector by `net.DCC` over bins that span the box x 1.25
- back to the image: `p / r + (W, H) / 2 - S / (2 r)` for keypoints and boxes (boxes clipped to the network input
  first, as the reference)

`scores` is the person score, `keypoint_scores` the visibility probabilities; people come best first.
"""

from __future__ import annotations

import copy
import functools
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from torch import nn

from fastforks._core.checkpoint import NUMPY_ARRAYS, latin1_encode
from fastforks._core.upload import device_tensor
from fastforks._optimize import optimize
from fastforks.kernels import box_nms, cudnn_hacc, pose_warp
from fastforks.pose._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs, plan_graphs

from .net import DCC, RTMO, Head, Neck, cells, convert
from .params import AB_BITS, IOU_EPS, PAD, PADDING, STRIDES, WARP_BITS, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context


def _to_warp(q: torch.Tensor) -> torch.Tensor:
    """1/1024 px integers as OpenCV `warpAffine` rounds them to 1/32 px."""
    shift = 1 << (AB_BITS - WARP_BITS)
    return torch.floor((q + shift // 2) / shift) / (1 << WARP_BITS)


def _coordinates(ih: int, iw: int, size: int, r: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounded source columns and rows of the square OpenCV warp."""
    one = float(1 << AB_BITS)
    i = torch.arange(size, dtype=torch.float64)  # float64 on the CPU: the reference's double arithmetic
    x = _to_warp(round((iw / 2 - size / (2 * r)) * one) + (i / r * one).round())
    y = _to_warp(((ih / 2 - size / (2 * r) + i / r) * one).round())
    return x, y


@functools.lru_cache(maxsize=16)
def _cuda_coordinates(ih: int, iw: int, size: int, device: torch.device) -> torch.Tensor:
    r = min(size / iw, size / ih)
    return torch.stack(_coordinates(ih, iw, size, r)).to(device=device, dtype=torch.float32)


def _cuda_letterbox(image: torch.Tensor, size: int) -> tuple[torch.Tensor, float]:
    ih, iw = image.shape[-2:]
    return pose_warp.letterbox(image, _cuda_coordinates(ih, iw, size, image.device)), min(size / iw, size / ih)


def letterbox(image: torch.Tensor, size: int) -> tuple[torch.Tensor, float]:
    """(`[1, 3, size, size]` in 0..255 (integers), scale `r`) of `image` `[1, 3, H, W]` in [0, 1] (module docstring)."""
    ih, iw = image.shape[-2:]
    r = min(size / iw, size / ih)
    if image.device.type == "cuda":
        x, y = _cuda_coordinates(ih, iw, size, image.device).unbind()
    else:
        x, y = _coordinates(ih, iw, size, r)
    x0, y0 = x.floor(), y.floor()
    fx, fy = (x - x0).float().to(image.device), (y - y0).float().to(image.device)
    # One border pixel of the fill value around the image: every tap outside reads it
    src = torch.nn.functional.pad((image[0].float() * 255).round(), (1, 1, 1, 1), value=PAD)
    xi, xj = ((t.clamp(-1, iw).long() + 1).to(image.device) for t in (x0, x0 + 1))
    yi, yj = ((t.clamp(-1, ih).long() + 1).to(image.device) for t in (y0, y0 + 1))
    # Weights are multiples of 1/32: both blends are exact in float32, as OpenCV's integers
    rows = src[:, yi] * (1 - fy)[:, None] + src[:, yj] * fy[:, None]
    out = rows[:, :, xi] * (1 - fx) + rows[:, :, xj] * fx
    return torch.floor(out + 0.5)[None], r  # OpenCV rounds half up to uint8


def priors(size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(cell centres `[N, 2]` x, y in network input pixels, strides `[N]`), the maps row by row, stride 16 first."""
    points, strides = [], []
    for s in STRIDES:
        c = torch.arange(size // s, device=device, dtype=torch.float32) * s + (s - 1) / 2
        points.append(torch.stack([c.expand(len(c), -1), c[:, None].expand(-1, len(c))], -1).reshape(-1, 2))
        strides.append(torch.full((len(c) ** 2,), float(s), device=device))
    return torch.cat(points), torch.cat(strides)


def nms(boxes: torch.Tensor, iou: float) -> torch.Tensor:
    """Indices greedy NMS keeps of `[n, 4]` boxes sorted best first (a box goes if a kept one overlaps it > `iou`)."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    wh = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:]) - torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    overlap = wh.clamp(min=0).prod(-1)
    over = (overlap / (area[:, None] + area[None] - overlap).clamp(min=IOU_EPS) > iou).cpu()
    gone = torch.zeros(boxes.shape[0], dtype=torch.bool)
    keep = []
    for i in range(boxes.shape[0]):  # the people of one image: short
        if not gone[i]:
            keep.append(i)
            gone |= over[i]
    return device_tensor(keep, dtype=torch.long, device=boxes.device)


class Portable(Runner):
    """Plain PyTorch: letterbox on the device, float16 network on CUDA, float32 decoding."""

    dtypes = ("float32", "float16")
    Params = Params
    needs_boxes: ClassVar[bool] = False
    compiled_methods = ("__call__", "estimate_batch")
    # images per network call (`estimate_batch`): launch bound (RTX 5060 Ti, Windows, fp16, 8 frames 480 x 640, ms per
    # frame: rtmo-t 12.7 -> 4.8, rtmo-s 12.8 -> 5.6, rtmo-m 14.4 -> 7.2, rtmo-l 18.3 -> 9.5); the network input is
    # the fixed letterbox size, so memory does not grow with the image
    batch = 8
    resize = staticmethod(letterbox)
    suppress = staticmethod(nms)

    def __init__(self, ctx: Context) -> None:
        """Build the network with the checkpoint (BatchNorm folded) on the device."""
        super().__init__(ctx)
        a: Params = ctx.params
        net_sd, dcc_sd = convert(ctx.state_dict(key="state_dict", strip="", extra=extra()))
        net = RTMO(a)
        net.load_state_dict(net_sd)
        self.net = net.eval().to(ctx.device, ctx.torch_dtype)
        if ctx.mode == "portable" and ctx.device.type == "cuda" and ctx.dtype == "float16":
            for conv in self.net.modules():
                if isinstance(conv, torch.nn.Conv2d):
                    conv.to(memory_format=torch.channels_last)
        dcc = DCC(a)
        dcc.load_state_dict(dcc_sd)
        self.dcc = dcc.eval().to(ctx.device)
        self.prior, self.stride = priors(a.size, ctx.device)

    def dense(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """float32 per-cell outputs (`net.Head.forward`) of the letterboxed image `[B, 3, S, S]` in 0..255."""
        return tuple(t.float() for t in self.net(x.to(self.ctx.torch_dtype)))

    def people(self, dense: tuple[torch.Tensor, ...], r: float, height: int, width: int) -> dict[str, torch.Tensor]:
        """The people of one image from its per-cell outputs (module docstring)."""
        a: Params = self.ctx.params
        cls, box, _, _ = (t[0] for t in dense)
        score = cls.sigmoid()
        idx = (score > a.score_threshold).nonzero()[:, 0]
        idx = idx[score[idx].argsort(descending=True, stable=True)]
        boxes = self.boxes(box, idx)
        keep = self.suppress(boxes, a.nms_iou)
        return self.found(dense, idx[keep], boxes[keep], r, height, width)

    def found(  # noqa: PLR0913, PLR0917 - the network's outputs, the people and the letterbox
        self, dense: tuple[torch.Tensor, ...], idx: torch.Tensor, boxes: torch.Tensor, r: float, height: int, width: int
    ) -> dict[str, torch.Tensor]:
        """The people at the cells `idx` with their boxes `[P, 4]` (network input pixels), in the image's pixels."""
        a: Params = self.ctx.params
        cls, _, vis, vec = (t[0] for t in dense)
        kp = self.keypoints(*self.pose_inputs(vec, idx, boxes))
        offset = device_tensor([width, height], device=kp.device) / 2 - a.size / (2 * r)
        return {
            "keypoints": kp / r + offset,
            "keypoint_scores": vis[idx].sigmoid(),
            "scores": cls.sigmoid()[idx],
            "boxes": boxes.clamp(0, a.size) / r + offset.repeat(2),
        }

    def boxes(self, box: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Boxes `[P, 4]` (corners, network input pixels) of the cells `idx`."""
        stride = self.stride[idx, None]
        xy = box[idx, :2] * stride + self.prior[idx]
        wh = box[idx, 2:].exp() * stride
        return torch.cat([xy - wh / 2, xy + wh / 2], 1)

    def pose_inputs(self, vec: torch.Tensor, idx: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`DCC.forward`'s arguments for the people at the cells `idx`."""
        centre = (boxes[:, :2] + boxes[:, 2:]) / 2
        return vec[idx], centre, (boxes[:, 2:] - boxes[:, :2]) * PADDING, self.prior[idx]

    def keypoints(
        self, vec: torch.Tensor, centre: torch.Tensor, scale: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Keypoints `[P, K, 2]` of the kept people (`DCC.forward`)."""
        return self.dcc(vec, centre, scale, grid)

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """The people in the image with their keypoints."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        x, r = self.resize(image, self.ctx.params.size)
        return self.people(self.dense(x), r, *image.shape[-2:])

    def estimate_batch(self, images: torch.Tensor, boxes: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        """The people of each image of `[B, 3, H, W]`: letterboxed one by one, one network call, decoded per image."""
        assert all(b is None for b in boxes)  # noqa: S101 - one-stage: the task API passes no boxes
        size = self.ctx.params.size
        boxed = [self.resize(images[i : i + 1], size) for i in range(images.shape[0])]
        dense = self.dense(torch.cat([x for x, _ in boxed]))
        h, w = images.shape[-2:]
        return [self.people(tuple(t[i : i + 1] for t in dense), r, h, w) for i, (_, r) in enumerate(boxed)]

    def module(self) -> torch.nn.Module:
        """The network: images `[B, 3, S, S]` RGB in [0, 1] at the network size -> `net.Head.forward` per cell."""

        def fn(_net: Any, x: torch.Tensor) -> tuple[torch.Tensor, ...]:  # noqa: ANN401 - the network
            return self.dense(x * 255)

        return Forward(self.net, fn, output_names=("class_logits", "box_offsets", "visibility_logits", "pose_vectors"))


# kernels: the network's graph also finds the people among the CANDIDATES best cells and decodes the first PEOPLE; the
# host reads the counts once. More people are decoded after it, padded to the next of DCC_ROWS and replayed from that
# CUDA graph (the decoding is ~60 tiny kernels; eager they cost rtmo-s ~0.7 ms of host launches per image on Windows);
# still more people run eagerly. More candidates: people are found after the network too
CANDIDATES = box_nms.ROWS  # fixed: the one-launch NMS takes no more
PEOPLE = 16  # fixed: a speed choice (not the architecture): any count gives the same people
DCC_ROWS = 16, 64  # fixed: graph rows, a speed choice (not the architecture): any count gives the same keypoints


class _GraphedDCC:
    """`DCC` on the kept people padded to 16 or 64 rows (copies of the first), from a CUDA graph for each.

    The DCC is per person (its attention runs over one person's keypoints), so the padding rows change no real row.
    """

    def __init__(self, dcc: DCC, *, enabled: bool, capture_after: int) -> None:
        self.dcc = dcc
        self.graphs = SmallShapeGraphs(
            dcc,
            pixels=DCC_ROWS[-1],
            graphs=len(DCC_ROWS),
            enabled=enabled,
            capture_after=capture_after,
            capture_warmup=False,
            size=lambda v, *_: v.shape[0],
        )

    def __call__(
        self, vec: torch.Tensor, centre: torch.Tensor, scale: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Keypoints `[P, K, 2]` (`DCC.forward`)."""
        p = vec.shape[0]
        if p == 0 or p > DCC_ROWS[-1]:
            return self.dcc(vec, centre, scale, grid)
        rows = next(n for n in DCC_ROWS if n >= p)
        padded = [torch.cat([t, t[:1].expand(rows - p, *t.shape[1:])]) for t in (vec, centre, scale, grid)]
        return self.graphs(*padded)[:p]


class _Fuse(nn.Module):
    """`Neck.fuse` as a module, for `optimize`."""

    def __init__(self, neck: Neck) -> None:
        super().__init__()
        self.neck = neck

    def forward(self, f3: torch.Tensor, f4: torch.Tensor, p5: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.neck.fuse(f3, f4, p5)


class _Maps(nn.Module):
    """`Head.maps` of one map as a module, for `optimize`: only that map's layers, in float32."""

    def __init__(self, head: Head, i: int) -> None:
        super().__init__()
        self.head = type(head).__new__(type(head))  # no copy: the original head is dropped after the maps
        nn.Module.__init__(self.head)
        for name, layers in head.named_children():
            setattr(self.head, name, nn.ModuleList([layers[i]]))  # ty: ignore[not-subscriptable] - ModuleLists
        self.head.float()

    def forward(self, f: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.head.maps(0, f)


class Kernels(Portable):
    """CUDA: backbone, neck convs and head through `fastforks._optimize` (fused conv kernels, fp16, channels-last).

    No layout copies between them; the neck's encoder layer stays the portable float16 module; decoding as `Portable`.
    """

    batch = 1  # the network graph is captured for one image
    resize = staticmethod(_cuda_letterbox)

    @staticmethod
    def suppress(boxes: torch.Tensor, iou: float) -> torch.Tensor:
        """Use the training implementation's lower bound on the union area."""
        return box_nms.indices(boxes, iou, IOU_EPS)

    def __init__(self, ctx: Context) -> None:
        """The portable network, then the optimized backbone, neck convs and head."""
        super().__init__(ctx)
        net = self.net
        fast = functools.partial(optimize, mode="kernels", device=ctx.device, family="cnn")
        self.backbone = fast(net.backbone.float())
        self.fuse = fast(_Fuse(copy.deepcopy(net.neck).float()))
        self.maps = [fast(_Maps(net.head, i)) for i in range(len(STRIDES))]
        neck = self.neck = net.neck.half()  # keep only the encoder part (`Neck.encoded`)
        neck.input_proj = nn.ModuleList([nn.Identity(), nn.Identity(), neck.input_proj[2]])
        for name in ("lateral_convs", "fpn_blocks", "downsample_convs", "pan_blocks", "projector"):
            setattr(neck, name, nn.ModuleList())
        del net.backbone, net.head  # the optimized copies replace the portable modules
        self.graphs = plan_graphs(self._eager, cudnn_hacc.capture_after(), enabled=ctx.params.cuda_graphs)
        self.dcc_graph = _GraphedDCC(self.dcc, enabled=ctx.params.cuda_graphs, capture_after=cudnn_hacc.capture_after())

    def release_graphs(self) -> None:
        """Release the fixed-size network graph, the crowds' DCC graphs and their workspaces."""
        if self.graphs is not None:
            self.graphs.release()
        self.dcc_graph.graphs.release()

    def keypoints(
        self, vec: torch.Tensor, centre: torch.Tensor, scale: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Keypoints `[P, K, 2]` of the kept people, from the DCC graph."""
        return self.dcc_graph(vec, centre, scale, grid)

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """The people in the image with their keypoints, network and decoding from one graph."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        size = self.ctx.params.size
        (h, w), (x, r) = image.shape[-2:], self.resize(image, size)
        offset = np.array([w, h], np.float32) / 2 - np.float32(size / (2 * r))  # float32 steps, as `people` on CUDA
        place = device_tensor([1 / np.float32(r), *offset], dtype=torch.float32, device=x.device)
        read = functools.partial(self._read, r=r, height=h, width=w)
        out = self.graphs.run((x.device, tuple(x.shape)), x, place, post=read) if self.graphs is not None else None
        return read(self._eager(x, place)) if out is None else out

    def dense(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The per-cell outputs, a repeated batch from a graph where that measures faster (Linux)."""
        if self.graphs is not None and self.graphs.measures():
            out = self.graphs.run((x.device, tuple(x.shape), "dense"), x)
            if out is not None:
                return out
        return self._dense(x)

    def _eager(self, x: torch.Tensor, place: torch.Tensor | None = None) -> tuple[Any, ...]:
        """The per-cell outputs, `[candidates, people]`, the best people's cells and boxes, the first ones' results.

        `place`: 1 / scale and x, y offset of the letterbox (None: only the per-cell outputs). The last tensor
        has `PEOPLE` rows each of scores, boxes, keypoints and their scores, best first.
        """
        a: Params = self.ctx.params
        dense = self._dense(x)
        if place is None:
            return dense
        cls, box, vis, vec = (t[0] for t in dense)
        score, idx = cls.sigmoid().sort(descending=True, stable=True)
        some = score[:CANDIDATES] > a.score_threshold
        idx = idx[:CANDIDATES]
        boxes = self.boxes(box, idx)
        keep = box_nms.mask(boxes, a.nms_iou, IOU_EPS) & some
        order = torch.arange(len(keep), 0, -1, device=x.device)
        at = (keep * order).topk(DCC_ROWS[-1]).indices  # the kept rows in their order, then others
        best, corners = idx[at], boxes[at]
        at, idx, boxes = at[:PEOPLE], best[:PEOPLE], corners[:PEOPLE]
        kp = self.dcc(*self.pose_inputs(vec, idx, boxes))
        scale, offset = place[0], place[1:]
        parts = score[at], boxes.clamp(0, a.size) * scale + offset.repeat(2), kp * scale + offset, vis[idx].sigmoid()
        counts = torch.stack(((score > a.score_threshold).sum(), keep.sum()))
        return dense, counts, best, corners, torch.cat([p.flatten() for p in parts])

    def _read(self, out: tuple[Any, ...], *, r: float, height: int, width: int) -> dict[str, torch.Tensor]:
        """The people of `_eager`'s outputs as new tensors (the outputs may be a graph's buffers)."""
        dense, counts, best, corners, flat = out
        candidates, people = counts.tolist()
        if candidates > CANDIDATES or people > len(best):
            return self.people(dense, r, height, width)
        if people > PEOPLE:
            return self.found(dense, best[:people], corners[:people], r, height, width)
        k = self.ctx.params.keypoints
        score, boxes, kp, vis = flat.clone().split([PEOPLE * n for n in (1, 4, 2 * k, k)])
        return {
            "keypoints": kp.view(-1, k, 2)[:people],
            "keypoint_scores": vis.view(-1, k)[:people],
            "scores": score[:people],
            "boxes": boxes.view(-1, 4)[:people],
        }

    def _dense(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """float32 per-cell outputs of the letterboxed image `[B, 3, S, S]` in 0..255."""
        c3, c4, c5 = self.backbone.forward_native(x)
        p5 = self.neck.encoded(c5)
        feats = self.fuse.forward_native(c3, c4, p5)
        return tuple(t.float() for t in cells([m.forward_native(f) for m, f in zip(self.maps, feats, strict=True)]))


def extra() -> dict[tuple[str, str], object]:
    """What the mmpose checkpoints pickle besides tensors: the meta's numpy arrays and their latin-1 byte strings."""
    return {**NUMPY_ARRAYS, ("_codecs", "encode"): latin1_encode}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}


class _OneImage(Portable):
    """Portable for the graph switch's MLX port: one image per call, as before batching."""

    batch = 1


# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(_OneImage, half_wino_f32=True),  # rtmo-l keypoints p99 0.98 -> 0.31 in fp16
}
