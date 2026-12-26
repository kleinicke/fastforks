"""RTMDet runners: image -> boxes, scores and classes (mmdetection `inference_detector`).

Follows the test pipeline and `RTMDetHead.predict` of the reference:

- input: the uint8 image is resized to fit `size x size` keeping its aspect ratio (factor `size / longer side`, new
  sides `int(side * factor + 0.5)`; OpenCV's 8-bit `INTER_LINEAR`, reproduced on the device: bit-exact with OpenCV
  4.10 on arm64 for 36 size pairs of noise and smooth images, measured), put top-left on a `size x size` canvas of
  114s and normalised with the mmdet means / stds (0..255). Small images are enlarged
- network: CSPNeXt, PAFPN, head -> per cell of the stride 8 / 16 / 32 maps a logit per class and four distances
- postprocess: sigmoid scores; per level the candidates at or above the score threshold (the best `nms_pre`); boxes
  = the cell's point -+ the distances, clamped to the canvas, divided by the resize factors (width and height each
  their own, as the rounded sizes give them), empty boxes dropped; class-wise NMS (`nms_iou`, torchvision's
  operator on boxes shifted by `label * (largest coordinate + 1)`, as mmcv's `batched_nms`; from 10000 boxes on in
  several calls, `classwise_nms`), best `max_detections`

The reference configs test with score threshold 0.001 and 300 detections (COCO protocol; the person detectors 0.05 and
100); here `score_threshold` (0.05) and `max_detections` (100) are options as in the other detection families. NMS is
greedy, so thresholding before it equals thresholding after it. Boxes are not clamped to the image, as upstream: an
object at the right or bottom border can reach into the padding.

Portable runs the network in float16 on CUDA (channels-last), scores and boxes in float32. Kernels runs the whole
network through `fastforks._optimize` (fused conv + SiLU / residual / concat kernels, fp16, channels-last) and replays
normalisation, network and box decoding from one CUDA graph per batch size (the input is always `size x size`; one
image and one batch size are kept). The resize to the canvas replays from a graph of its own per input shape (two
kept), captured when a shape comes a second time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import NUMPY_ARRAYS, Inert, latin1_encode, numeric_scalar
from fastforks._core.errors import InputError
from fastforks._core.layout import conv_layout
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks._optimize import optimize
from fastforks.detection._cv2_resize import cv2_linear
from fastforks.detection._ops import classwise_nms
from fastforks.detection._runner import Forward, Runner, joined, list_graphs, sizes
from fastforks.kernels import ocr_levels
from fastforks.shared import mlx_wrap
from fastforks.shared.cspnext import Attention
from fastforks.shared.cuda_graphs import GraphCache

from .net import RTMDet, convert, decode, points
from .params import MEAN, PAD, STD, STRIDES, Params, fit

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.detection._runner import Context


def canvas(image: torch.Tensor, size: int, resize: Callable[..., torch.Tensor] = cv2_linear) -> torch.Tensor:
    """`[B, 3, H, W]` RGB in [0, 1] or uint8 -> the padded uint8 `[B, 3, size, size]` canvas."""
    h, w = image.shape[-2:]
    nh, nw = fit(h, w, size)
    x = image.new_full((image.shape[0], 3, size, size), int(PAD), dtype=torch.uint8)  # exact: the levels are integers
    x[..., :nh, :nw] = resize(image, nh, nw, 1.0 if image.dtype == torch.uint8 else 255.0)
    return x


class Portable(Runner):
    """Plain PyTorch: float16 network on CUDA (channels-last), float32 scores, boxes and NMS."""

    dtypes = ("float32", "float16")
    Params = Params
    uint8_input = True
    batch = None  # `detect_batch`: a batch of images in one network call (candidates and NMS per image)
    lists = True
    compiled_methods = ("__call__", "detect_batch")

    def __init__(self, ctx: Context) -> None:
        """Build the network with the checkpoint (BatchNorm folded) on the device."""
        super().__init__(ctx)
        self.mf = conv_layout(ctx.device)
        self.net = _network(ctx).to(ctx.device, ctx.torch_dtype).to(memory_format=self.mf)
        self._tables(ctx)
        if ctx.device.type == "mps":  # MPS reduces over two axes ~30x slower than over one (same result)
            for m in self.net.modules():
                if isinstance(m, Attention):
                    override(m, _attention_mps)

    def _tables(self, ctx: Context) -> None:
        """Normalisation, the cell grid and the cell range of each level."""
        p: Params = ctx.params
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)
        self.grid = points(p.size, p.size, ctx.device)
        cells = [(p.size // s) ** 2 for s in STRIDES]
        self.levels = [(sum(cells[:i]), sum(cells[: i + 1])) for i in range(len(cells))]  # cell ranges per level

    def run(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The head maps of a normalised float32 input."""
        return self.net(x.to(self.ctx.torch_dtype).contiguous(memory_format=self.mf))

    def predict(self, x: torch.Tensor, grid: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """float32 class logits `[B, N, classes]` and boxes `[B, N, 4]` (network pixels) of `x` in 0..255."""
        return decode(self.run((x - self.mean) / self.std), *grid, exp_on_reg=self.ctx.params.exp_on_reg)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits `[B, N, classes]` and boxes `[B, N, 4]` of the canvases."""
        return self.predict(x, self.grid)

    def candidates(self, logits: torch.Tensor, score_threshold: float) -> tuple[torch.Tensor, ...]:
        """Cell, label and score of every class score at or above the threshold (cells ascending)."""
        scores = logits.sigmoid()
        cell, label = (scores >= score_threshold).nonzero(as_tuple=True)
        return cell, label, scores[cell, label]

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """The reference's test pipeline and box postprocessing on one image."""
        return self.detect_batch(image, score_threshold)[0]

    def detect_batch(
        self, images: torch.Tensor | list[torch.Tensor], score_threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` on each image of `[B, 3, H, W]` or of a list, the network run once on all."""
        logits, boxes = self._forward(joined(images, self.fit_canvas))
        out = []
        for i, (h, w) in enumerate(sizes(images)):
            nh, nw = fit(h, w, self.ctx.params.size)
            out.append(self._finish(logits[i], boxes[i], (nw / w, nh / h), score_threshold))
        return out

    def fit_canvas(self, images: torch.Tensor) -> torch.Tensor:
        """The padded canvases of `[B, 3, H, W]` images (see `canvas`)."""
        return canvas(images, self.ctx.params.size)

    def _finish(
        self, logits: torch.Tensor, boxes: torch.Tensor, factors: tuple[float, float], score_threshold: float
    ) -> dict[str, torch.Tensor]:
        """Candidates, box scaling, NMS and the best `max_detections` of one image's cells."""
        p: Params = self.ctx.params
        sx, sy = factors
        cell, label, score = self.candidates(logits, score_threshold)
        if cell.numel() > p.nms_pre:  # only then can a level hold more than `nms_pre`
            parts = []
            for lo, hi in self.levels:
                m = ((cell >= lo) & (cell < hi)).nonzero()[:, 0]
                parts.append(m[score[m].topk(p.nms_pre).indices] if m.numel() > p.nms_pre else m)
            sel = torch.cat(parts)
            cell, label, score = cell[sel], label[sel], score[sel]
        out = boxes[cell].clamp_(0, p.size) / device_tensor([sx, sy, sx, sy], device=boxes.device, dtype=boxes.dtype)
        # the reference's `min_bbox_size = 0`, as indices: one host sync for the three outputs and the size check
        ok = ((out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])).nonzero()[:, 0]
        out, label, score = out[ok], label[ok], score[ok]
        if out.numel():
            keep = classwise_nms(out, score, label, p.nms_iou)[: p.max_detections]
            out, label, score = out[keep], label[keep], score[keep]
        return {"boxes": out, "scores": score, "labels": label}

    def module(self) -> torch.nn.Module:
        """The network: RGB `[B, 3, H, W]` in `[0, 1]`, H and W multiples of 32 (no resize, no padding; default 640).

        Returns the class logits `[B, N, classes]` (apply a sigmoid) and the boxes `[B, N, 4]` (`x0, y0, x1, y1` in
        pixels of the given input, before clamping and NMS); N = the cells of the stride 8, 16 and 32 maps.
        """

        def fn(_net: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - the network
            h, w = x.shape[-2:]
            if h % STRIDES[-1] or w % STRIDES[-1]:
                msg = (
                    f"RTMDet module() / export takes H and W that are multiples of {STRIDES[-1]} (it does not pad), "
                    f"got {h}x{w}; the model call fits and pads any size"
                )
                raise InputError(msg)
            grid = self.grid if (h, w) == (self.ctx.params.size,) * 2 else points(h, w, x.device)
            return self.predict(x.mul(255).round(), grid)

        return Forward(self.net, fn, output_names=("logits", "boxes"))


class Kernels(Portable):
    """CUDA: the network through `fastforks._optimize`, replayed with normalisation and box decoding from a graph."""

    def __init__(self, ctx: Context) -> None:
        """The portable network, then its optimized copy and the graph cache."""
        super().__init__(ctx)
        self.net = optimize(self.net.float(), mode="kernels", device=ctx.device, family="cnn")
        self.graphs = list_graphs(GraphCache)(self._eager) if ctx.params.cuda_graphs else None
        # the canvas, a graph of its own per input shape (RTX 5060 Ti: 0.04 ms less per call than its three launches);
        # images of varying sizes still replay the network graph, which only depends on the batch size
        self.canvases = GraphCache(self._canvas, graphs=2) if ctx.params.cuda_graphs else None

    def run(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The head maps of a normalised float32 input (the optimized network converts dtype and layout itself)."""
        return self.net(x)

    def fit_canvas(self, images: torch.Tensor) -> torch.Tensor:
        """The canvases from the input shape's graph once it is captured, else eagerly."""
        key = (images.device, images.dtype, tuple(images.shape))
        x = self.canvases.run(key, images) if self.canvases is not None else None
        return self._canvas(images) if x is None else x

    def _canvas(self, images: torch.Tensor) -> torch.Tensor:
        """The padded canvases, each image resized in one launch."""
        return canvas(images, self.ctx.params.size, ocr_levels.cv2_linear)

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        """Logits and boxes of the canvases as one float32 `[B, N, classes + 4]` tensor (one graph output)."""
        logits, boxes = self.predict(x, self.grid)
        return torch.cat((logits, boxes), -1)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.graphs.run((x.device, tuple(x.shape)), x) if self.graphs is not None else None
        if out is None:
            out = self._eager(x)
        return out[..., :-4], out[..., -4:]

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pools."""
        for cache in (self.graphs, self.canvases):
            if cache is not None:
                cache.release()


def _network(ctx: Context) -> RTMDet:
    """The float32 CPU network with the checkpoint, its batch norms folded."""
    net = RTMDet(ctx.params)
    net.load_state_dict(convert(ctx.state_dict(key="state_dict", strip="", extra=extra())))
    return net.eval()


def _attention_mps(self: Attention, x: torch.Tensor) -> torch.Tensor:
    """`Attention.forward` with the spatial mean over one flattened axis (MPS: `mean((2, 3))` is ~30x slower)."""
    return x * F.hardsigmoid(self.fc(x.flatten(2).mean(-1)[..., None, None]))


def extra() -> dict[tuple[str, str], object]:
    """What the mmdet checkpoints pickle besides tensors: numpy arrays / scalars of the meta, and the training log."""
    logs = {
        ("mmengine.logging.history_buffer", "HistoryBuffer"): Inert,
        ("mmengine.logging.message_hub", "MessageHub"): Inert,
    }
    scalar = numeric_scalar
    scalars = {(m, "scalar"): scalar for m in ("numpy.core.multiarray", "numpy._core.multiarray")}
    return {**NUMPY_ARRAYS, ("_codecs", "encode"): latin1_encode, **logs, **scalars}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
