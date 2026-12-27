"""Text-line crops as PaddleOCR / PaddleX cut them (`CropByPolys`, quad mode), on the device, bit-exact.

Upstream: `cv2.minAreaRect` of the int quad -> `cv2.boxPoints` -> `get_mini_boxes` order -> `get_rotate_crop_image`
(crop size from the corner distances, `cv2.getPerspectiveTransform`, `cv2.warpPerspective` with `INTER_CUBIC` and
`BORDER_REPLICATE`, `np.rot90` if the crop is at least 1.5 times as high as wide). This reproduces OpenCV's
arithmetic: the 8 x 8 LU solve and the 3 x 3 inverse in float64, the per-block coordinate sums of
`WarpPerspectiveInvoker` (float64, rounded to 1/32 pixel), the 16-bit bicubic table (`initInterTab2D`, A = -0.75)
and the fixed-point sum of `remapBicubic`. Without float64 on the device (MPS) the coordinates are computed on the
CPU.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.lazy import lazy
from fastforks._core.upload import device_tensor
from fastforks.ocr._db import hull_order, min_area_rect, mini_boxes

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

__all__ = ["crop_quads", "crop_sources", "perspectives", "rotate_tall", "sort_quads"]

TAB = 32  # fixed: OpenCV INTER_TAB_SIZE (1/32 pixel)
SCALE = 1 << 15  # fixed: OpenCV INTER_REMAP_COEF_SCALE
BLOCK = 32  # fixed: WarpPerspectiveInvoker BLOCK_SZ
LINE_GAP = 10  # fixed: SortQuadBoxes swaps neighbours less than 10 px apart in y
TALL = 1.5  # fixed: get_rotate_crop_image rotates crops with h / w >= 1.5
COORD_CHUNK = 1 << 20  # crop pixels whose coordinates are computed together (bounds the float64 temporaries)


def sort_quads(quads: np.ndarray) -> np.ndarray:
    """PaddleX `SortQuadBoxes`: the order (indices) of `[N, 4, 2]` quads, top to bottom, then left to right per line.

    Sorted by the first corner's (y, x), then neighbours less than 10 px apart in y swap while the later one is
    further left (upstream's bubble pass).
    """
    n, corner = len(quads), quads[:, 0].astype(np.int64).tolist()
    order = sorted(range(n), key=lambda i: (corner[i][1], corner[i][0]))
    for i in range(n - 1):
        for j in range(i, -1, -1):
            a, b = corner[order[j + 1]], corner[order[j]]
            if abs(a[1] - b[1]) < LINE_GAP and a[0] < b[0]:
                order[j], order[j + 1] = order[j + 1], order[j]
            else:
                break
    return np.array(order, dtype=np.int64)


def crop_sources(quads: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Source corners `[N, 4, 2]` float32 and crop sizes `(h, w)` of int quads, as `get_minarea_rect_crop`."""
    hulls = [hull_order([(x, y) for x, y in q]) for q in quads.astype(np.int32).tolist()]
    src, _ = mini_boxes(min_area_rect(hulls))
    d = src - np.roll(src, -1, 1)  # corners 0-1, 1-2, 2-3, 3-0
    side = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])
    w, h = np.maximum(side[:, 0], side[:, 2]).astype(int), np.maximum(side[:, 1], side[:, 3]).astype(int)
    return src, list(zip(h.tolist(), w.tolist(), strict=True))


def _lu_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """OpenCV `LUImpl` (partial pivoting, float64) of `a x = b` for a batch: `a` `[N, M, M]`, `b` `[N, M]`.

    Both are overwritten; every element sees the same float64 operations in the same order as OpenCV's loops.
    """
    rows, m = np.arange(len(a)), a.shape[1]
    for i in range(m):
        k = i + np.abs(a[:, i:, i]).argmax(1)  # first row with the largest |pivot|
        ak, bk = a[rows, k], b[rows, k]
        a[rows, k], b[rows, k] = a[:, i], b[:, i]
        a[:, i], b[:, i] = ak, bk
        d = -1 / a[:, i, i]
        alpha = a[:, i + 1 :, i] * d[:, None]
        a[:, i + 1 :, i + 1 :] += alpha[..., None] * a[:, i, None, i + 1 :]
        b[:, i + 1 :] += alpha * b[:, i, None]
    for i in range(m - 1, -1, -1):
        s = b[:, i].copy()
        for c in range(i + 1, m):
            s -= a[:, i, c] * b[:, c]
        b[:, i] = s / a[:, i, i]
    return b


def perspectives(src: np.ndarray, sizes: list[tuple[int, int]]) -> list[list[float]]:
    """Row-major 3 x 3 maps from crop pixels to `src` pixels, as `warpPerspective` inverts `getPerspectiveTransform`.

    One map per crop: `src` `[N, 4, 2]` float32 corners, `sizes` `(h, w)`; computed for all crops at once.
    """
    n = len(sizes)
    hw = np.array(sizes, np.float32).reshape(n, 2)
    zero, h, w = np.zeros(n, np.float32), hw[:, 0], hw[:, 1]
    dst = np.stack([np.stack(c, 1) for c in ((zero, zero), (w, zero), (w, h), (zero, h))], 1)
    a = np.zeros((n, 8, 8))
    b = np.zeros((n, 8))
    for i in range(4):
        sx, sy, dx, dy = src[:, i, 0], src[:, i, 1], dst[:, i, 0], dst[:, i, 1]  # float32: OpenCV's Point2f products
        a[:, i, 0] = a[:, i + 4, 3] = sx
        a[:, i, 1] = a[:, i + 4, 4] = sy
        a[:, i, 2] = a[:, i + 4, 5] = 1.0
        a[:, i, 6] = -(sx * dx)
        a[:, i, 7] = -(sy * dx)
        a[:, i + 4, 6] = -(sx * dy)
        a[:, i + 4, 7] = -(sy * dy)
        b[:, i], b[:, i + 4] = dx, dy
    m = _lu_solve(a, b)
    (s00, s01, s02, s10, s11, s12, s20, s21), s22 = m.T, 1.0
    det = s00 * (s11 * s22 - s12 * s21) - s01 * (s10 * s22 - s12 * s20) + s02 * (s10 * s21 - s11 * s20)
    d = 1.0 / det
    return np.stack(
        [
            (s11 * s22 - s12 * s21) * d,
            (s02 * s21 - s01 * s22) * d,
            (s01 * s12 - s02 * s11) * d,
            (s12 * s20 - s10 * s22) * d,
            (s00 * s22 - s02 * s20) * d,
            (s02 * s10 - s00 * s12) * d,
            (s10 * s21 - s11 * s20) * d,
            (s01 * s20 - s00 * s21) * d,
            (s00 * s11 - s01 * s10) * d,
        ],
        1,
    ).tolist()


@functools.cache
def _cubic_table() -> np.ndarray:
    """OpenCV's `BicubicTab_i`: `[32 * 32, 16]` int16 weights (sum 2^15) per 1/32-pixel fraction (y, x)."""
    f32 = np.float32
    a = f32(-0.75)
    tab = np.zeros((TAB, 4), f32)
    for i in range(TAB):
        x = f32(i) * f32(1.0 / TAB)
        x1, x2 = x + f32(1), f32(1) - x
        c0 = ((a * x1 - f32(5) * a) * x1 + f32(8) * a) * x1 - f32(4) * a
        c1 = (((a + f32(2)) * x - (a + f32(3))) * x) * x + f32(1)
        c2 = (((a + f32(2)) * x2 - (a + f32(3))) * x2) * x2 + f32(1)
        tab[i] = c0, c1, c2, f32(1) - c0 - c1 - c2
    out = np.zeros((TAB * TAB, 16), np.int16)
    for i in range(TAB):
        for j in range(TAB):
            # saturate_cast<short>(cvRound(.)): ties to even, 1.0 -> 32767 (the sum fix-up below adds the rest)
            v = np.rint((tab[i][:, None] * tab[j][None, :]) * f32(SCALE)).clip(-SCALE, SCALE - 1).astype(np.int32)
            diff = int(v.sum()) - SCALE
            if diff:
                mk, big = (2, 2), (2, 2)  # OpenCV searches taps 2..3 (ksize / 2 onwards)
                for k1 in (2, 3):
                    for k2 in (2, 3):
                        if v[k1, k2] < v[mk]:
                            mk = (k1, k2)
                        elif v[k1, k2] > v[big]:
                            big = (k1, k2)
                v[big if diff < 0 else mk] -= diff
            out[i * TAB + j] = v.reshape(-1)
    return out


def _coords(
    mats: list[list[float]], sizes: list[tuple[int, int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integer source pixel (x, y) and table index of every crop pixel (all crops concatenated, row-major).

    The crops are computed together, up to `COORD_CHUNK` pixels at a time (a few launches per chunk, not per crop);
    each pixel takes its crop's matrix row and block layout, so the float64 sums are the per-crop ones.
    """
    f64 = torch.float64
    m = device_tensor(mats, dtype=f64, device=device)
    layout = []  # per crop: (width, block width, first pixel in its chunk, pixels)
    for h, w in sizes:
        bw = min(BLOCK * BLOCK // min(BLOCK // 2, h), w)
        layout.append((w, bw, h * w))
    parts, start_crop = [], 0
    while start_crop < len(sizes):
        end, total = start_crop, 0
        while end < len(sizes) and (end == start_crop or total + layout[end][2] <= COORD_CHUNK):
            total += layout[end][2]
            end += 1
        offsets = np.cumsum([0] + [n for _, _, n in layout[start_crop:end]])[:-1]
        meta = device_tensor(
            [(w, bw, int(o), n) for (w, bw, n), o in zip(layout[start_crop:end], offsets, strict=True)],
            dtype=torch.int64,
            device=device,
        )
        crop = torch.repeat_interleave(torch.arange(end - start_crop, device=device), meta[:, 3], output_size=total)
        pos = torch.arange(total, device=device) - meta[crop, 2]
        width, bw = meta[crop, 0], meta[crop, 1]
        row, col = pos // width, pos % width
        start = (col // bw * bw).to(f64)
        x1 = (col % bw).to(f64)
        y = row.to(f64)
        mc = m[start_crop:end]

        def r(k: int, mc: torch.Tensor = mc, crop: torch.Tensor = crop) -> torch.Tensor:
            return mc[:, k][crop]  # entry k of each pixel's crop matrix

        r0, r3, r6 = r(0), r(3), r(6)
        x0 = r0 * start + r(1) * y + r(2)  # per block row start, as WarpPerspectiveInvoker
        y0 = r3 * start + r(4) * y + r(5)
        ww = r6 * start + r(7) * y + r(8) + r6 * x1
        ww = torch.where(ww != 0, TAB / torch.where(ww != 0, ww, 1), 0)
        lim = float(2**31 - 1)
        xs = ((x0 + r0 * x1) * ww).clamp(-lim - 1, lim).round()  # saturate_cast<int>: ties to even
        ys = ((y0 + r3 * x1) * ww).clamp(-lim - 1, lim).round()
        parts.append(torch.stack((xs, ys)))
        start_crop = end
    xy = torch.cat(parts, 1).to(torch.int64)
    alpha = (xy[1] & (TAB - 1)) * TAB + (xy[0] & (TAB - 1))
    pix = (xy >> 5).clamp(-(2**15), 2**15 - 1)  # saturate_cast<short>
    return pix[0], pix[1], alpha


def crop_quads(image: torch.Tensor, src: np.ndarray, sizes: list[tuple[int, int]]) -> list[torch.Tensor]:
    """`get_rotate_crop_image` without the rotation: `[3, h, w]` uint8 crops of a `[3, H, W]` uint8 image.

    Args:
        image: Source image, uint8 (any channel order).
        src: Source corners `[N, 4, 2]` float32 (top-left, top-right, bottom-right, bottom-left), `crop_sources`.
        sizes: Crop sizes `(h, w)`, `crop_sources`.
    """
    if not sizes:
        return []
    dev = image.device if image.device.type != "mps" else torch.device("cpu")  # MPS has no float64
    mats = perspectives(src, sizes)
    sx, sy, alpha = (t.to(image.device) for t in _coords(mats, sizes, dev))
    hgt, wid = image.shape[-2:]
    # [16, P]: tap k's weights contiguous (a `[P, 16]` column is a stride-16 read the vectorized kernels skip)
    table = torch.from_numpy(_cubic_table().T.copy()).to(image.device, torch.int32)[:, alpha]
    flat = image.reshape(image.shape[0], -1)
    acc = torch.zeros(image.shape[0], sx.shape[0], dtype=torch.int32, device=image.device)
    cols = [(sx + (k2 - 1)).clamp_(0, wid - 1) for k2 in range(4)]  # BORDER_REPLICATE
    for k1 in range(4):
        row = (sy + (k1 - 1)).clamp_(0, hgt - 1) * wid
        for k2 in range(4):
            idx = row + cols[k2]
            acc += flat[:, idx].to(torch.int32) * table[k1 * 4 + k2]
    out = ((acc + SCALE // 2) >> 15).clamp_(0, 255).to(torch.uint8)
    crops = out.split([h * w for h, w in sizes], 1)
    return [c.view(-1, h, w) for c, (h, w) in zip(crops, sizes, strict=True)]


def crop_quads_kernel(image: torch.Tensor, src: np.ndarray, sizes: list[tuple[int, int]]) -> list[torch.Tensor]:
    """`crop_quads` on a CUDA image with the `ocr_levels.warp_crops` kernel (one launch for all crops, bit-equal)."""
    from fastforks.kernels import ocr_levels  # noqa: PLC0415 - the kernels runners only

    if not sizes:
        return []
    mats = perspectives(src, sizes)
    first = np.cumsum([0] + [h * w for h, w in sizes])
    starts = first[:-1].tolist()
    meta = [(h, w, min(BLOCK * BLOCK // min(BLOCK // 2, h), w), f) for (h, w), f in zip(sizes, starts, strict=True)]
    dev = image.device
    out = ocr_levels.warp_crops(
        image.contiguous(),
        device_tensor(mats, dtype=torch.float64, device=dev),
        device_tensor(meta, dtype=torch.int32, device=dev),
        _cubic_table_on(dev),
        int(first[-1]),
        max(h * w for h, w in sizes),
    )
    return [c.view(-1, h, w) for c, (h, w) in zip(out.split([h * w for h, w in sizes], 1), sizes, strict=True)]


@functools.cache
def _cubic_table_on(device: torch.device) -> torch.Tensor:
    return torch.from_numpy(_cubic_table()).to(device)


def rotate_tall(crop: torch.Tensor) -> torch.Tensor:
    """`np.rot90` (counter-clockwise) of a `[C, h, w]` crop with `h / w >= 1.5`, as `get_rotate_crop_image`."""
    h, w = crop.shape[-2:]
    return torch.rot90(crop, 1, (-2, -1)) if h * 1.0 / w >= TALL else crop
