"""The OCR pipeline steps of `_runner` on NumPy arrays (no PyTorch): the same integer arithmetic, bit for bit.

For the array runners (`Runner.arrays = "numpy"`, the MLX ports): detector input, 8-connected components, DB boxes,
perspective crops, recogniser batches and greedy CTC decoding of NumPy images.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.detection._cv2_host import cv2_linear_host
from fastforks.ocr import _crop, _db
from fastforks.ocr._runner import (
    DET_MEAN,
    DET_STD,
    DET_THRESH,
    MAX_CANDIDATES,
    REC_HEIGHT,
    det_size,
    rec_width,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

__all__ = ["ctc_best", "ctc_decode_best", "det_input", "levels", "line_crops", "rec_batches", "text_boxes"]

F32 = np.float32


def levels(image: np.ndarray) -> np.ndarray:
    """`[B, 3, H, W]` RGB (uint8 or float in [0, 1]) -> uint8 BGR, as OpenCV reads an image file."""
    x = image if image.dtype == np.uint8 else np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(x[:, ::-1])


def det_input(bgr: np.ndarray) -> np.ndarray:
    """`[1, 3, H, W]` uint8 BGR -> the detector input `[1, 3, h, w]` float32 (OpenCV linear resize, normalised)."""
    size = det_size(*bgr.shape[-2:])
    x = (cv2_linear_host(bgr, *size) if size != tuple(bgr.shape[-2:]) else bgr).astype(F32)
    for c in range(3):  # NormalizeImage: x * (1/255/std) + (-mean/std), both float32 roundings
        x[:, c] *= F32(1.0 / 255.0 / DET_STD[c])
        x[:, c] += F32(-DET_MEAN[c] / DET_STD[c])
    return x


def components(mask: np.ndarray) -> list[_db.Rows]:
    """8-connected components of a `[h, w]` bool map, in OpenCV's label order (raster order of the first pixel).

    Each component as its rows: `(y ascending, leftmost x, rightmost x)`. The horizontal runs of set pixels are
    merged across adjacent rows where they touch (also diagonally) with a union-find.
    """
    m = np.pad(mask, ((0, 0), (1, 1)))
    d = np.diff(m.astype(np.int8), axis=1)
    ry, rs = np.nonzero(d == 1)
    _, re = np.nonzero(d == -1)  # one past the run's last pixel
    n = len(ry)
    if n == 0:
        return []
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ys, xs0, xs1 = ry.tolist(), rs.tolist(), (re - 1).tolist()
    first = {y: i for i, y in reversed(list(enumerate(ys)))}  # first run of each row
    for i in range(n):
        j = first.get(ys[i] + 1)  # the runs of the next row touching run i
        while j is not None and j < n and ys[j] == ys[i] + 1 and xs0[j] <= xs1[i] + 1:
            if xs1[j] >= xs0[i] - 1:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)  # the root is the first run in raster order
            j += 1
    root = np.array([find(i) for i in range(n)])
    order = np.lexsort((ry, root))  # components by their first run, rows ascending within
    root, ry, rs, re = root[order], ry[order], rs[order], re[order]
    starts = np.flatnonzero(np.diff(root, prepend=-1))
    ends = [*starts[1:], n]
    out = []
    for a, b in zip(starts, ends, strict=True):
        rows, x0, x1 = ry[a:b], rs[a:b], re[a:b] - 1
        keep = np.flatnonzero(np.diff(rows, prepend=-1))  # one entry per row
        out.append(
            (
                rows[keep],
                np.minimum.reduceat(x0, keep),
                np.maximum.reduceat(x1, keep),
            )
        )
    return out


def text_boxes(
    pred: np.ndarray,
    size: tuple[int, int],
    *,
    box_threshold: float,
    unclip_ratio: float,
    max_candidates: int = MAX_CANDIDATES,
) -> np.ndarray:
    """PaddleX `DBPostProcess` + `SortQuadBoxes`: int32 quads `[N, 4, 2]` in `size` (h, w) pixels, reading order."""
    comps = components(pred > np.asarray(DET_THRESH, pred.dtype))
    quads, _ = _db.boxes_from_rows(
        pred.astype(F32),
        comps,
        size,
        box_thresh=box_threshold,
        unclip_ratio=unclip_ratio,
        max_candidates=max_candidates,
    )
    return quads[_crop.sort_quads(quads)].astype(np.int32)


def _coords(mat: list[float], h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer source pixel (x, y) and table index of every pixel of one `h x w` crop (`_crop._coords`)."""
    bw = min(_crop.BLOCK * _crop.BLOCK // min(_crop.BLOCK // 2, h), w)
    row, col = np.divmod(np.arange(h * w), w)
    start = (col // bw * bw).astype(np.float64)
    x1 = (col % bw).astype(np.float64)
    y = row.astype(np.float64)
    r = [np.float64(v) for v in mat]
    x0 = r[0] * start + r[1] * y + r[2]
    y0 = r[3] * start + r[4] * y + r[5]
    ww = r[6] * start + r[7] * y + r[8] + r[6] * x1
    ok = ww != 0
    ww = np.where(ok, _crop.TAB / np.where(ok, ww, 1), 0)
    lim = float(2**31 - 1)
    xs = np.rint(np.clip((x0 + r[0] * x1) * ww, -lim - 1, lim))
    ys = np.rint(np.clip((y0 + r[3] * x1) * ww, -lim - 1, lim))
    xy = np.stack((xs, ys)).astype(np.int64)
    alpha = (xy[1] & (_crop.TAB - 1)) * _crop.TAB + (xy[0] & (_crop.TAB - 1))
    pix = np.clip(xy >> 5, -(2**15), 2**15 - 1)
    return pix[0], pix[1], alpha


def crop_quads(image: np.ndarray, src: np.ndarray, sizes: list[tuple[int, int]]) -> list[np.ndarray]:
    """`_crop.crop_quads` for a `[3, H, W]` uint8 NumPy image: `[3, h, w]` uint8 crops."""
    hgt, wid = image.shape[-2:]
    flat = image.reshape(image.shape[0], -1)
    table = _crop._cubic_table().T.astype(np.int32)  # noqa: SLF001 - the shared OpenCV weight table
    out = []
    for mat, (h, w) in zip(_crop.perspectives(src, sizes), sizes, strict=True):
        sx, sy, alpha = _coords(mat, h, w)
        tab = table[:, alpha]
        acc = np.zeros((image.shape[0], sx.shape[0]), np.int32)
        cols = [np.clip(sx + (k2 - 1), 0, wid - 1) for k2 in range(4)]  # BORDER_REPLICATE
        for k1 in range(4):
            rows = np.clip(sy + (k1 - 1), 0, hgt - 1) * wid
            for k2 in range(4):
                acc += flat[:, rows + cols[k2]].astype(np.int32) * tab[k1 * 4 + k2]
        out.append(np.clip((acc + _crop.SCALE // 2) >> 15, 0, 255).astype(np.uint8).reshape(-1, h, w))
    return out


def line_crops(bgr: np.ndarray, quads: np.ndarray) -> list[np.ndarray]:
    """PaddleX `CropByPolys` (quad): `[3, h, w]` uint8 crops of `[1, 3, H, W]` uint8 per quad, tall ones rotated."""
    src, sizes = _crop.crop_sources(quads)
    crops = crop_quads(bgr[0], src, sizes)
    return [
        np.ascontiguousarray(np.rot90(c, 1, (-2, -1))) if c.shape[1] * 1.0 / c.shape[2] >= _crop.TALL else c
        for c in crops
    ]


def rec_batches(crops: Sequence[np.ndarray], batch: int) -> Iterator[tuple[list[int], np.ndarray]]:
    """`_runner.rec_batches` on NumPy crops: input `[b, 3, 48, W]` float32 in [-1, 1]."""
    order = sorted(range(len(crops)), key=lambda i: crops[i].shape[2] / float(crops[i].shape[1]))
    for start in range(0, len(order), batch):
        ids = order[start : start + batch]
        sizes = [rec_width(*crops[i].shape[1:]) for i in ids]
        x = np.zeros((len(ids), 3, REC_HEIGHT, max(p for _, p in sizes)), F32)
        for k, (i, (rw, _)) in enumerate(zip(ids, sizes, strict=True)):
            line = cv2_linear_host(crops[i][None], REC_HEIGHT, rw)[0].astype(F32)
            x[k, :, :, :rw] = (line / F32(255) - F32(0.5)) / F32(0.5)
        yield ids, x


def ctc_best(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The greedy step probabilities and classes `[B, T]` of the `[B, T, classes]` probabilities."""
    p = probs.astype(F32)
    k = p.argmax(-1)
    return np.take_along_axis(p, k[..., None], -1)[..., 0], k


def ctc_decode_best(p: np.ndarray, k: np.ndarray, chars: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """PaddleX `CTCLabelDecode` of `ctc_best`: repeated classes merge, blanks drop, score = mean kept probability."""
    texts, scores = [], np.zeros(len(k), F32)
    for b in range(len(k)):
        keep = np.ones(k.shape[1], bool)
        keep[1:] = k[b, 1:] != k[b, :-1]
        keep &= k[b] != 0
        texts.append("".join(chars[c] for c in k[b, keep]))
        if keep.any():
            scores[b] = np.mean(p[b, keep])
    return texts, scores
