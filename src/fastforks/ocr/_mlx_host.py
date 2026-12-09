"""The OCR pipeline of the MLX ports, `_host`'s pixel steps on the Apple GPU: the same values, bit for bit.

OpenCV's 8-bit linear resize (detector input, recogniser lines), the bicubic perspective sampling of the text-line
crops and the greedy CTC step of the recogniser's probabilities as Metal kernels and MLX operations; no PyTorch. The
crop coordinates stay on the CPU (OpenCV sums them in float64, which Metal lacks), as do the DB boxes and the CTC
decoding (`_host`); `read` runs these steps around the two networks. The kernels read every image size from their
inputs, so one pipeline serves all sizes.
"""

from __future__ import annotations

import functools
import os
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.detection._cv2_host import taps
from fastforks.ocr import _crop, _host
from fastforks.ocr._runner import DET_MEAN, DET_STD, REC_HEIGHT, det_size, rec_width

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = ["Crops", "ctc_best", "det_input", "line_crops", "read", "rec_batches"]

F32 = np.float32
_THREADS = 4  # threads at most for the crop coordinates of one image
_THREADED = 1 << 19  # crop pixels of one image from which they share the coordinates (below, a few milliseconds)

_RESIZE = metal_kernel(
    name="ocr_cv2_linear_levels",
    input_names=["src", "meta", "xt", "yt", "lut"],
    output_names=["out"],
    source="""
        // one thread per output pixel: OpenCV's 8-bit INTER_LINEAR (11-bit weights, its two shifts) of 3 planes of
        // image `n`, then each level through the plane's float32 table. `meta[n]`: the image's first pixel, its width,
        // the distance between its planes and the output width (zeros to the right of it). The general formula gives
        // OpenCV's copy at equal sizes and its 2 x 2 area mean at an exact 2x shrink.
        uint ox = thread_position_in_grid.x, oy = thread_position_in_grid.y, n = thread_position_in_grid.z;
        size_t wo = xt_shape[1], ho = yt_shape[1];
        size_t at = ((size_t(n) * ho + oy) * wo + ox) * 3;
        if (int(ox) >= meta[4 * n + 3]) {
            for (int c = 0; c < 3; ++c) out[at + c] = 0.0f;
            return;
        }
        size_t xi = (size_t(n) * wo + ox) * 4, yi = (size_t(n) * ho + oy) * 4;
        int x0 = xt[xi], x1 = xt[xi + 1], a0 = xt[xi + 2], a1 = xt[xi + 3];
        int y0 = yt[yi], y1 = yt[yi + 1], b0 = yt[yi + 2], b1 = yt[yi + 3];
        size_t base = size_t(meta[4 * n]), w = size_t(meta[4 * n + 1]), plane = size_t(meta[4 * n + 2]);
        for (int c = 0; c < 3; ++c) {
            size_t p = base + c * plane;
            int r0 = (int(src[p + y0 * w + x0]) * a0 + int(src[p + y0 * w + x1]) * a1) >> 4;
            int r1 = (int(src[p + y1 * w + x0]) * a0 + int(src[p + y1 * w + x1]) * a1) >> 4;
            int v = (((r0 * b0) >> 16) + ((r1 * b1) >> 16) + 2) >> 2;
            out[at + c] = lut[c * 256 + (v & 255)];
        }
    """,
)

_CUBIC = metal_kernel(
    name="ocr_cv2_warp_cubic",
    input_names=["src", "coords", "table"],
    output_names=["out"],
    source="""
        // one thread per crop pixel: OpenCV's remapBicubic (16 taps, int16 weights summing to 2^15, replicated
        // border) of 3 planes. `coords` `[3, P]`: source pixel x, y and the weight table's row of every pixel.
        uint p = thread_position_in_grid.x;
        int h = src_shape[1], w = src_shape[2];
        size_t total = coords_shape[1];
        int sx = coords[p], sy = coords[total + p];
        size_t row = size_t(coords[2 * total + p]) * 16;
        int3 acc = int3(0);
        for (int k1 = 0; k1 < 4; ++k1) {
            size_t line = size_t(clamp(sy + k1 - 1, 0, h - 1)) * w;
            for (int k2 = 0; k2 < 4; ++k2) {
                size_t i = line + clamp(sx + k2 - 1, 0, w - 1);
                int3 v = int3(src[i], src[size_t(h) * w + i], src[2 * size_t(h) * w + i]);
                acc += v * int(table[row + k1 * 4 + k2]);
            }
        }
        for (int c = 0; c < 3; ++c) out[size_t(c) * total + p] = uchar(clamp((acc[c] + (1 << 14)) >> 15, 0, 255));
    """,
)


@functools.cache
def _table() -> mx.array:
    return mx.array(_crop._cubic_table().astype(np.int32))  # noqa: SLF001 - the shared OpenCV weight table


@functools.cache
def _det_lut() -> mx.array:
    """`[3, 256]` float32: `NormalizeImage` of every level, `x * (1/255/std) + (-mean/std)` with both roundings."""
    x = np.arange(256, dtype=F32)
    return mx.array(np.stack([x * F32(1.0 / 255.0 / s) + F32(-m / s) for m, s in zip(DET_MEAN, DET_STD, strict=True)]))


@functools.cache
def _rec_lut() -> mx.array:
    x = (np.arange(256, dtype=F32) / F32(255) - F32(0.5)) / F32(0.5)
    return mx.array(np.stack((x, x, x)))


def _axis(n_in: int, n_out: int, *, rows: bool) -> np.ndarray:
    return np.stack(taps(n_in, n_out, rows=rows), axis=1).astype(np.int32)  # [n_out, 4]


def det_input(bgr: np.ndarray) -> mx.array:
    """`_host.det_input` of `[1, 3, H, W]` uint8 BGR, channels last: `[1, h, w, 3]` float32."""
    hin, win = bgr.shape[-2:]
    h, w = det_size(hin, win)
    return _RESIZE(
        inputs=[
            mx.array(bgr[0]),
            mx.array([[0, win, hin * win, w]], mx.int32),
            mx.array(_axis(win, w, rows=False)[None]),
            mx.array(_axis(hin, h, rows=True)[None]),
            _det_lut(),
        ],
        grid=(w, h, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(1, h, w, 3)],
        output_dtypes=[mx.float32],
    )[0]


def _coords(mat: list[float], out: np.ndarray) -> None:
    """`_host._coords` of one crop into `out` `[3, h, w]` int16: source x, source y, weight table row.

    Row and column terms broadcast against each other (the same float64 sums in the same order); every value fits
    int16 (x and y are saturated to it, there are 1024 rows of weights).
    """
    h, w = out.shape[1:]
    bw = min(_crop.BLOCK * _crop.BLOCK // min(_crop.BLOCK // 2, h), w)
    col = np.arange(w)
    start = (col // bw * bw).astype(np.float64)
    x1 = (col % bw).astype(np.float64)
    y = np.arange(h, dtype=np.float64)[:, None]
    r = [np.float64(v) for v in mat]
    ww = r[6] * start + r[7] * y + r[8] + r[6] * x1
    if ww.all():
        np.divide(_crop.TAB, ww, out=ww)
    else:
        ok = ww != 0
        ww = np.where(ok, _crop.TAB / np.where(ok, ww, 1), 0)
    lim = float(2**31 - 1)
    low = []
    for c in (0, 1):
        v = r[3 * c] * start + r[3 * c + 1] * y + r[3 * c + 2]  # per block row start
        v += r[3 * c] * x1
        v *= ww
        np.clip(v, -lim - 1, lim, out=v)
        i = np.rint(v, out=v).astype(np.int32)
        low.append(i & (_crop.TAB - 1))
        i >>= 5
        out[c] = np.clip(i, -(2**15), 2**15 - 1, out=i)
    out[2] = low[1] * _crop.TAB + low[0]


@functools.cache
def _pool() -> ThreadPoolExecutor:  # one pool for the process (MLX does not survive a fork, so neither must it)
    return ThreadPoolExecutor(min(_THREADS, os.cpu_count() or 1), thread_name_prefix="fastforks-ocr")


def _all_coords(jobs: list[tuple[list[float], np.ndarray]], pixels: int) -> None:
    """`_coords` of every `(mat, out)`, the crops of a large page on `_pool` (NumPy releases the GIL)."""
    if pixels >= _THREADED and len(jobs) > 1:
        try:
            list(_pool().map(_coords, *zip(*jobs, strict=True)))
        except RuntimeError:  # interpreter shutdown (an `atexit` handler): no new work for threads
            pass
        else:
            return
    for mat, out in jobs:
        _coords(mat, out)


class Crops:
    """The text-line crops of one image: `levels` `[3, P]` uint8, crop `i` `shapes[i] = (h, w)` from `offsets[i]`."""

    def __init__(self, levels: mx.array | None, shapes: list[tuple[int, int]], offsets: list[int]) -> None:
        """The buffer of all crops, row-major one after the other."""
        self.levels, self.shapes, self.offsets = levels, shapes, offsets

    def __len__(self) -> int:
        """Number of crops."""
        return len(self.shapes)

    def crop(self, i: int) -> np.ndarray:
        """Crop `i` as `[3, h, w]` uint8."""
        assert self.levels is not None  # noqa: S101
        (h, w), a = self.shapes[i], self.offsets[i]
        return np.array(self.levels[:, a : a + h * w]).reshape(3, h, w)


def line_crops(bgr: np.ndarray, quads: np.ndarray) -> Crops:
    """`_host.line_crops` of `[1, 3, H, W]` uint8: every quad's crop, tall ones rotated, in one GPU buffer."""
    src, sizes = _crop.crop_sources(quads)
    shapes, offsets, total = [], [], 0
    for h, w in sizes:
        shapes.append((w, h) if h * 1.0 / w >= _crop.TALL else (h, w))
        offsets.append(total)
        total += h * w
    if total == 0:
        return Crops(None, shapes, offsets)
    coords = np.empty((3, total), np.int16)  # of all crops, each written in place
    jobs = []
    for mat, (h, w), shape, at in zip(_crop.perspectives(src, sizes), sizes, shapes, offsets, strict=True):
        out = coords[:, at : at + h * w].reshape(3, *shape)
        jobs.append((mat, out if shape == (h, w) else np.rot90(out, -1, (1, 2))))  # written through the view, rotated
    _all_coords(jobs, total)
    levels = _CUBIC(
        inputs=[mx.array(bgr[0]), mx.array(coords), _table()],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(3, total)],
        output_dtypes=[mx.uint8],
    )[0]
    mx.eval(levels)
    return Crops(levels, shapes, offsets)


def rec_batches(crops: Crops, batch: int) -> Iterator[tuple[list[int], mx.array]]:
    """`_host.rec_batches` of `line_crops`' buffer, channels last: `[b, 48, W, 3]` float32 in [-1, 1]."""
    shapes = crops.shapes
    order = sorted(range(len(crops)), key=lambda i: shapes[i][1] / float(shapes[i][0]))
    for start in range(0, len(order), batch):
        ids = order[start : start + batch]
        sizes = [rec_width(*shapes[i]) for i in ids]
        width = max(p for _, p in sizes)
        xt = np.zeros((len(ids), width, 4), np.int32)
        yt = np.zeros((len(ids), REC_HEIGHT, 4), np.int32)
        meta = np.zeros((len(ids), 4), np.int32)
        assert crops.levels is not None  # noqa: S101
        total = crops.levels.shape[1]
        for k, (i, (rw, _)) in enumerate(zip(ids, sizes, strict=True)):
            h, w = shapes[i]
            xt[k, :rw] = _axis(w, rw, rows=False)
            yt[k] = _axis(h, REC_HEIGHT, rows=True)
            meta[k] = crops.offsets[i], w, total, rw
        yield (
            ids,
            _RESIZE(
                inputs=[crops.levels, mx.array(meta), mx.array(xt), mx.array(yt), _rec_lut()],
                grid=(width, REC_HEIGHT, len(ids)),
                threadgroup=(32, 8, 1),
                output_shapes=[(len(ids), REC_HEIGHT, width, 3)],
                output_dtypes=[mx.float32],
            )[0],
        )


def ctc_best(probs: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """`_host.ctc_best` of `[B, T, classes]` probabilities: only the best of every step comes back to the CPU."""
    k = mx.argmax(probs, axis=-1)
    p = mx.max(probs, axis=-1)
    mx.eval(p, k)
    return np.array(p), np.array(k).astype(np.int64)


def read(  # noqa: PLR0913 - the pipeline's two networks, dictionary and fixed parameters
    image: np.ndarray,
    det: Callable[[mx.array], np.ndarray],
    rec: Callable[[mx.array], mx.array],
    chars: Sequence[str],
    *,
    batch: int,
    box_threshold: float,
    unclip_ratio: float,
    max_candidates: int,
) -> dict[str, np.ndarray | list[str]]:
    """The text lines of a `[1, 3, H, W]` RGB image (PaddleX's OCR pipeline).

    `det`: `det_input` -> the `[h, w]` shrink map. `rec`: a `rec_batches` input -> `[b, T, classes]` probabilities.
    """
    bgr = _host.levels(image)
    quads = _host.text_boxes(
        det(det_input(bgr)),
        (bgr.shape[-2], bgr.shape[-1]),
        box_threshold=box_threshold,
        unclip_ratio=unclip_ratio,
        max_candidates=max_candidates,
    )
    crops = line_crops(bgr, quads)
    texts, scores = [""] * len(crops), np.zeros(len(crops), F32)
    for ids, x in rec_batches(crops, batch):
        t, s = _host.ctc_decode_best(*ctc_best(rec(x)), chars)
        for k, i in enumerate(ids):
            texts[i], scores[i] = t[k], s[k]
    return {"boxes": quads.astype(F32), "texts": texts, "scores": scores}
