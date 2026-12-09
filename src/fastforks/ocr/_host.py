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

    Each component as its rows: `(y ascending, leftmost x, rightmost x)`.
    """
    rows = np.flatnonzero(mask.any(axis=1))  # a text map: most rows are empty
    if not len(rows):
        return []
    m = mask[rows]
    w = m.shape[1]
    edge = np.empty((len(rows), w + 1), bool)  # True at a run's first pixel and one past its last
    edge[:, 0], edge[:, w] = m[:, 0], m[:, -1]
    np.not_equal(m[:, 1:], m[:, :-1], out=edge[:, 1:w])
    at = np.flatnonzero(edge)  # in raster order: start, end, start, end, ...
    r, rs = np.divmod(at[0::2], w + 1)
    re = at[1::2] - r * (w + 1)
    ry = rows[r]
    root = _roots(ry, rs, re, w)
    order = np.argsort(root, kind="stable")  # components by their first run, rows ascending within
    root, ry, rs, re = root[order], ry[order], rs[order], re[order]
    new = np.diff(root, prepend=-1) != 0
    keep = np.flatnonzero(new | (np.diff(ry, prepend=-1) != 0))  # one entry per component and row
    y, x0, x1 = ry[keep], np.minimum.reduceat(rs, keep), np.maximum.reduceat(re, keep) - 1
    starts = np.flatnonzero(new[keep]).tolist()
    return [(y[a:b], x0[a:b], x1[a:b]) for a, b in zip(starts, [*starts[1:], len(keep)], strict=True)]


def _roots(ry: np.ndarray, rs: np.ndarray, re: np.ndarray, w: int) -> np.ndarray:
    """The component of every run of set pixels (raster order, `re` one past the end): the index of its first run.

    Runs of adjacent rows are joined where they touch (also diagonally): all joins at once, each round hooking the
    larger root of a pair under the smaller and then shortening every path to its root.
    """
    n, step = len(ry), w + 2
    below = (ry + 1) * step
    # the runs `j` of the next row touching run `i` (`rs[j] <= re[i]` and `re[j] >= rs[i]`) are the range `lo..hi`
    lo = np.searchsorted(ry * step + re, below + rs, side="left")
    count = np.maximum(np.searchsorted(ry * step + rs, below + re, side="right") - lo, 0)
    i = np.repeat(np.arange(n), count)
    j = np.arange(len(i)) + np.repeat(lo - np.cumsum(count) + count, count)
    root = np.arange(n)
    while True:
        a, b = root[i], root[j]
        apart = a != b
        if not apart.any():
            return root
        i, j, a, b = i[apart], j[apart], a[apart], b[apart]
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(up := root[root], root):
            root = up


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


PACK = 4  # channels per packed pixel (bytes of a uint32)
TAPS = 16  # bicubic taps per output pixel
CHUNK = 1 << 16  # output pixels per block of gathered taps


def crop_quads(image: np.ndarray, src: np.ndarray, sizes: list[tuple[int, int]]) -> list[np.ndarray]:
    """`_crop.crop_quads` for a `[3, H, W]` uint8 NumPy image: `[3, h, w]` uint8 crops."""
    if not sizes:  # a page without text
        return []
    hgt, wid = image.shape[-2:]
    chans = image.shape[0]
    table = _crop._cubic_table().T.astype(np.int32)  # noqa: SLF001 - the shared OpenCV weight table
    pixels = sum(h * w for h, w in sizes)
    packed = None
    if chans <= PACK and hgt * wid <= TAPS * pixels:  # one pixel per uint32: a tap gathers every channel at once
        packed = np.zeros((hgt, wid, PACK), np.uint8)
        packed[..., :chans] = image.transpose(1, 2, 0)
        packed = packed.reshape(-1).view(np.uint32)
    flat = image.reshape(chans, -1)
    coords = [_coords(mat, h, w) for mat, (h, w) in zip(_crop.perspectives(src, sizes), sizes, strict=True)]
    sx, sy, alpha = (np.concatenate(c) for c in zip(*coords, strict=True))  # every crop's pixels in one pass
    tab = table[:, alpha]
    if packed is not None:
        acc = np.empty((chans, sx.shape[0]), np.int32)
        for lo in range(0, sx.shape[0], CHUNK):  # bounds the [16, n, 4] int32 tap block
            part = slice(lo, lo + CHUNK)
            cols = np.stack([np.clip(sx[part] + (k - 1), 0, wid - 1) for k in range(4)])  # BORDER_REPLICATE
            rows = np.stack([np.clip(sy[part] + (k - 1), 0, hgt - 1) * wid for k in range(4)])
            taps = packed[(rows[:, None] + cols[None]).reshape(TAPS, -1)].view(np.uint8).reshape(TAPS, -1, PACK)
            acc[:, part] = np.einsum("kn,knc->cn", tab[:, part], taps.astype(np.int32))[:chans]
    else:
        cols = [np.clip(sx + (k2 - 1), 0, wid - 1) for k2 in range(4)]
        acc = np.zeros((chans, sx.shape[0]), np.int32)
        for k1 in range(4):
            rows = np.clip(sy + (k1 - 1), 0, hgt - 1) * wid
            for k2 in range(4):
                acc += flat[:, rows + cols[k2]].astype(np.int32) * tab[k1 * 4 + k2]
    pix = np.clip((acc + _crop.SCALE // 2) >> 15, 0, 255).astype(np.uint8)
    out, at = [], 0
    for h, w in sizes:
        out.append(pix[:, at : at + h * w].reshape(-1, h, w))
        at += h * w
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
