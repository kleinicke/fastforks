"""SAM 3 on Apple MLX (`device="mlx"`), NumPy in and out: image prompts import no PyTorch from a warm conversion cache.

The trunk, neck, text encoder and detector heads run in `mlx.core` operations (`net.mlx_net`), weights converted from
the checkpoint straight into MLX (no PyTorch twin) with the precision split of `model.Portable`. The processor's
resize (torch's CPU antialiased bilinear of the uint8 levels, `shared.mlx_pil.torch_u8_bilinear`, then mean / std),
the exemplar boxes' ROI weights (NumPy, `roi_weights`) and the mask upsampling (`shared.mlx_resize`) give the torch
CPU results bit for bit. The features are the neck levels in the run dtype (NCHW views of NHWC memory); a prompt on
them reads the MLX arrays they view (`_level`), not a copy. `video` runs the tracker on MLX as well
(`net.mlx_tracker`: its heads float32, the memory modules in the run dtype); it imports PyTorch for the frames'
resize (`model.prepare`, in the loader's thread) and returns torch tensors.
"""

from __future__ import annotations

import math
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError, OptionsError
from fastforks._core.preprocess import scale_host
from fastforks._core.runner import host
from fastforks.promptable_segmentation._runner import Runner

from .params import CONTEXT, GRID, MASK, ROI, SIZE, VISUAL, Params
from .tokenizer import ClipTokenizer

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from fastforks.promptable_segmentation._runner import Context

    from .net.mlx_tracker import Tracker

__all__ = ["RUNNERS", "MlxPortable", "roi_weights"]

_MASK_RESIZE_PIXELS = 8 << 20  # mask pixels upsampled per MLX evaluation, except for one larger mask


def _roi_axis(start: np.float32, end: np.float32, size: int, out: int) -> np.ndarray:
    """`net.sam3._roi_axis` in NumPy float32, the same operations in the same order: `[out, size]` weights."""
    f = np.float32
    length = max(end - start, f(1))
    step = length / f(out)
    grid = max(math.ceil(float(step)), 1)
    p = np.arange(out, dtype=f)[:, None]
    i = np.arange(grid, dtype=f)[None]
    pos = start + p * step + (i + f(0.5)) * step / f(grid)  # [out, grid]
    inside = (pos >= f(-1)) & (pos <= f(size))
    y = np.maximum(pos, f(0))
    low = np.floor(y)
    edge = low >= f(size - 1)
    low = np.where(edge, f(size - 1), low)
    y = np.where(edge, low, y)
    hi_w = (y - low) * inside
    lo_w = (f(1) - (y - low)) * inside
    high = np.where(edge, low, low + f(1))
    w = np.zeros((out, size), f)
    rows = np.arange(out)[:, None]
    np.add.at(w, (rows, low.astype(np.int64)), lo_w)  # unbuffered, in index order: as torch's `scatter_add_`
    np.add.at(w, (rows, high.astype(np.int64)), hi_w)
    return w / f(grid)


def roi_weights(boxes: np.ndarray, h: int, w: int, out: int = ROI) -> tuple[np.ndarray, np.ndarray]:
    """`net.sam3.roi_weights` in NumPy: row `[N, out, h]` and column `[N, out, w]` weights of `[N, 4]` cxcywh boxes."""
    cx, cy, bw, bh = (boxes[:, i] for i in range(4))
    half = np.float32(0.5)
    xyxy = np.stack([cx - half * bw, cy - half * bh, cx + half * bw, cy + half * bh], -1)
    xyxy = xyxy * np.array([w, h, w, h], np.float32)
    rows = np.stack([_roi_axis(b[1], b[3], h, out) for b in xyxy])
    cols = np.stack([_roi_axis(b[0], b[2], w, out) for b in xyxy])
    return rows, cols


def _exemplars(boxes: np.ndarray, labels: np.ndarray | None) -> list[np.ndarray]:
    """`model.exemplars` in NumPy: `[1, N, ...]` cxcywh boxes, labels (int32) and ROI weights of `[N, 4]` xyxy."""
    boxes = np.asarray(boxes, np.float32)
    x0, y0, x1, y1 = (boxes[:, i] for i in range(4))  # as Sam3Processor: box_xyxy_to_cxcywh
    two = np.float32(2)
    cxcywh = np.stack([(x0 + x1) / two, (y0 + y1) / two, x1 - x0, y1 - y0], -1)
    lab = np.ones(len(boxes), np.int32) if labels is None else np.asarray(labels).astype(np.int32)
    return [a[None] for a in (cxcywh, lab, *roi_weights(cxcywh, GRID, GRID))]


def _key(a: np.ndarray) -> tuple[object, ...]:
    """What identifies the memory an array views: address, shape, strides and dtype."""
    return (a.ctypes.data, a.shape, a.strides, a.dtype.str)


class MlxPortable(Runner):
    """The detector (and the video tracker) in `mlx.core` operations; weights from the conversion cache."""

    arrays = "numpy"
    uint8_input = True  # the processor resizes the 8-bit levels: uint8 images need no float32 copy
    dtypes = ("float32", "float16")
    Params = Params
    prompts = frozenset({"text", "boxes"})
    mask_size = (MASK, MASK)
    compiled_methods = ("embed", "concept")  # `segment_concept` tokenizes on the host, then calls `concept`
    video = True
    video_prompts = frozenset({"points", "boxes", "masks"})  # the tracker's prompts (frame 0)

    def __init__(self, ctx: Context) -> None:
        """The detector's weights in MLX, the tokenizer (weight files 1, 2)."""
        super().__init__(ctx)
        if ctx.params.stream:
            msg = "SAM 3 stream=True requires CUDA for image encoder transfers"
            raise OptionsError(msg)
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        from .net import mlx_net  # noqa: PLC0415 - imports mlx

        files = ctx.weights()
        self.tokenizer = ClipTokenizer(files[1], files[2], CONTEXT)
        self.mnet = mlx_net.Net(ctx)
        levels = np.broadcast_to(np.arange(256, dtype=np.float32) / np.float32(255), (1, 3, 1, 256))
        self._lut = mx.array(np.ascontiguousarray(scale_host(levels, ctx.io), np.float32).reshape(-1))
        # `embed`'s arrays -> the MLX arrays whose memory they view
        self._levels: dict[tuple[object, ...], tuple[weakref.ref[np.ndarray], Any]] = {}
        self._mlx_video: Tracker | None = None  # the tracker, read on the first `video` call

    def pixels(self, image: np.ndarray) -> Any:  # noqa: ANN401 - an mx.array
        """`[1, 3, H, W]` uint8 levels or float32 in [0, 1] -> the normalised network input `[1, 3, 1008, 1008]` (MLX).

        As `model.prepare(exact=True)`: floats rounded to uint8, torch's antialiased uint8 resize, `/ 255`, mean / std
        (`_lut`: that of each of the 256 levels per channel, so the resize stays on the GPU).
        """
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.mlx_pil import torch_u8_bilinear  # noqa: PLC0415 - imports mlx

        if image.dtype != np.uint8:
            image = np.rint(image * np.float32(255)).astype(np.uint8)  # checked in [0, 1]: as torch's cast
        y = torch_u8_bilinear(mx.array(np.ascontiguousarray(image)), (SIZE, SIZE))
        x = mx.take(self._lut, y.astype(mx.int32) + mx.arange(0, 768, 256, dtype=mx.int32).reshape(1, 3, 1, 1))
        mx.eval(x)  # the resize's buffers are free before the network runs
        return x

    def embed(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Neck levels `fpn0 [1, 256, 288, 288]`, `fpn1 [.., 144, 144]`, `fpn2 [.., 72, 72]` (run dtype)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = {}
        for i, f in enumerate(self.mnet.encode(self.pixels(image))):
            mx.eval(f)
            a = out[f"fpn{i}"] = np.array(f, copy=False).transpose(0, 3, 1, 2)
            key = _key(a)
            self._levels[key] = (weakref.ref(a, lambda _, key=key: self._levels.pop(key, None)), f)
        return out

    def _level(self, f: np.ndarray) -> Any:  # noqa: ANN401 - an mx.array
        """The NHWC MLX array of a neck level: the one `embed` returned `f` as a view of, else a copy of `f`.

        While `embed`'s array lives (a tensor made of it holds it) its memory is not reused, so the address names it.
        """
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        ref, a = self._levels.get(_key(f), (None, None))
        return a if ref is not None and ref() is not None else mx.array(np.ascontiguousarray(f.transpose(0, 2, 3, 1)))

    def segment_concept(  # ty: ignore[invalid-method-override] - an array runner
        self,
        features: dict[str, np.ndarray],
        text: str | None,
        boxes: np.ndarray | None = None,
        labels: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """`model._Sam3.segment_concept` in NumPy: every query's score, box and mask logits."""
        ids = self.tokenizer(VISUAL if text is None else text)
        ex = None if boxes is None or not len(boxes) else _exemplars(boxes, labels)
        return self.concept(ids, [features["fpn0"], features["fpn1"], features["fpn2"]], ex)

    def concept(
        self, ids: list[int], fpn: list[np.ndarray], ex: list[np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """`segment_concept` on token ids and the neck levels (one prompt, no padding)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        levels = [self._level(f) for f in fpn]
        fields = None if ex is None else [mx.array(np.ascontiguousarray(a)) for a in ex]
        out = self.mnet.detect(levels, ids, fields)
        mx.eval(*out)
        return {k: np.array(a) for k, a in zip(("scores", "boxes", "pred_masks"), out, strict=True)}

    def predict(self, features: object, size: tuple[int, int], **prompts: object) -> dict[str, np.ndarray]:  # noqa: ARG002  # ty: ignore[invalid-method-override]
        """Not used: SAM 3 takes concept prompts (the core sends text and boxes to `segment_concept`).

        Raises:
            InputError: Always.
        """
        msg = "SAM 3 takes concept prompts (text=... and / or exemplar input_boxes=...)"
        raise InputError(msg)

    def upsample(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Mask logits `[P, M, 288, 288]` -> `[P, M, H, W]` (bilinear, as upstream post-processing)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        return np.array(mlx_resize.bilinear(mx.array(np.ascontiguousarray(pred_masks)), size))

    def binary_masks(self, pred_masks: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """`upsample(pred_masks, size) > 0`, a few masks at a time: only the bool masks of all queries are held."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        p, m = pred_masks.shape[:2]
        group = max(1, _MASK_RESIZE_PIXELS // (m * size[0] * size[1]))
        out = np.empty((p, m, *size), np.bool_)
        for s in range(0, p, group):
            x = mx.array(np.ascontiguousarray(pred_masks[s : s + group]))
            out[s : s + group] = np.array(mlx_resize.bilinear(x, size) > 0)
        return out

    @host
    def track(  # noqa: PLR0913 - one argument per prompt kind
        self,
        frames: Callable[[int], np.ndarray],
        n_frames: int,
        size: tuple[int, int],
        *,
        points: np.ndarray | None,
        labels: np.ndarray | None,
        boxes: np.ndarray | None,
        masks: np.ndarray | None,
    ) -> dict[str, torch.Tensor]:
        """`model._Sam3.track` on MLX (`net.mlx_tracker`): PyTorch resizes the frames; results as torch tensors."""
        import torch  # noqa: PLC0415 - the frames' resize and the video results

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        from .model import prepare  # noqa: PLC0415 - imports torch
        from .net import mlx_tracker  # noqa: PLC0415 - imports mlx
        from .video import prefetch  # noqa: PLC0415 - imports torch

        if self._mlx_video is None:
            self._mlx_video = mlx_tracker.Tracker(mlx_tracker.cached(self.ctx), self.mnet.dt, self.mnet.pos)
        tracker = self._mlx_video
        coords = labs = mask = None
        if masks is not None:
            mask = tracker.prompt_mask(mx.array(np.ascontiguousarray(masks, np.float32)))
            p = masks.shape[0]
        else:
            (h, w) = size
            wh = np.array([w, h], dtype=np.float32)
            cs, ls = [], []
            if boxes is not None:
                cs.append(np.asarray(boxes, np.float32).reshape(-1, 2, 2) / wh * np.float32(SIZE))
                ls.append(np.broadcast_to(np.array([[2, 3]]), (boxes.shape[0], 2)))
            if points is not None and labels is not None:
                cs.append(np.asarray(points, np.float32) / wh * np.float32(SIZE))
                ls.append(np.asarray(labels))
            coords, labs = np.concatenate(cs, 1), np.concatenate(ls, 1).astype(np.int32)
            p = coords.shape[0]

        def feats(x: torch.Tensor) -> tuple[object, object, object]:
            l0, l1, l2 = self.mnet.tracker_neck(self.mnet.trunk(mx.array(x.contiguous().numpy())))
            return l2.astype(mx.float32), tracker.feat_s0(l0), tracker.feat_s1(l1)

        def load(t: int) -> torch.Tensor:
            frame = torch.from_numpy(np.require(frames(t), requirements=["C", "W"]))
            return prepare(frame, self.ctx, exact=True)

        # the uint8 resize of a frame runs in the loader's thread, while the GPU works on the frame before
        loaded = prefetch(load, n_frames)
        out = tracker.track((feats(x) for x in loaded), n_frames, size, p, coords=coords, labels=labs, mask=mask)
        return {k: torch.from_numpy(v) for k, v in out.items()}

    def module(self) -> torch.nn.Module:
        """No PyTorch module.

        Raises:
            NotImplementedError: Always.
        """
        msg = "SAM 3 on MLX has no PyTorch module; export from device='cpu'"
        raise NotImplementedError(msg)

    def networks(self) -> tuple[()]:
        """No PyTorch network: every weight lives on MLX."""
        return ()


RUNNERS = {"portable_mlx": MlxPortable}
