"""Recognise page tables, align row and column boundaries and assign OCR text to cells."""

from __future__ import annotations

import csv
import html
import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch
from fastforks.ocr._api import OCRResult

if TYPE_CHECKING:
    import torch

    from fastforks.detection import DetectionModel, DetectionResult
    from fastforks.ocr._api import OCRModel

__all__ = ["Table", "TableCell", "extract_tables"]

_Box = tuple[float, float, float, float]
_ROW_OVERLAP = 0.5
_DUPLICATE = 0.8


@dataclass(frozen=True)
class TableCell:
    """One cell at a zero-based row and column. The box is (left, top, right, bottom) on the input page."""

    row: int
    column: int
    rowspan: int
    colspan: int
    box: _Box
    text: str
    header: bool


@dataclass(frozen=True)
class Table:
    """A detected grid in reading order, with cell coordinates in original image pixels.

    A rotated crop is read after a clockwise quarter turn. The box excludes the crop padding.
    """

    box: _Box
    rotated: bool
    shape: tuple[int, int]
    cells: tuple[TableCell, ...]

    @property
    def rows(self) -> list[list[str]]:
        """Rectangular array of cell text, with merged cells filled only at their top left."""
        h, w = self.shape
        grid = [[""] * w for _ in range(h)]
        for cell in self.cells:
            grid[cell.row][cell.column] = cell.text
        return grid

    def to_csv(self) -> str:
        """CSV with one record per row, retaining empty cells and quoting embedded delimiters."""
        out = io.StringIO(newline="")
        csv.writer(out).writerows(self.rows)
        return out.getvalue()

    def to_html(self) -> str:
        """HTML table preserving merged cells, headers and escaped text."""
        out = ["<table>"]
        cells = iter(self.cells)
        cell = next(cells, None)
        for row in range(self.shape[0]):
            out.append("<tr>")
            while cell is not None and cell.row == row:
                tag = "th" if cell.header else "td"
                attrs = f' rowspan="{cell.rowspan}"' if cell.rowspan > 1 else ""
                if cell.colspan > 1:
                    attrs += f' colspan="{cell.colspan}"'
                out.append(f"<{tag}{attrs}>{html.escape(cell.text)}</{tag}>")
                cell = next(cells, None)
            out.append("</tr>")
        out.append("</table>")
        return "".join(out)


def _edges(intervals: np.ndarray) -> np.ndarray:
    """Drop duplicate proposals in descending score order and meet adjacent bands halfway."""
    kept: list[tuple[float, float]] = []
    for lo, hi in intervals:
        if hi > lo and not any(min(hi, b) - max(lo, a) > _DUPLICATE * min(hi - lo, b - a) for a, b in kept):
            kept.append((float(lo), float(hi)))
    if not kept:
        return np.empty(0)
    kept.sort()
    starts, ends = np.asarray(kept).T
    return np.r_[starts[0], (starts[1:] + ends[:-1]) / 2, ends[-1]]


def _covered(edges: np.ndarray, lo: float, hi: float) -> np.ndarray:
    overlap = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
    return np.flatnonzero(overlap >= _ROW_OVERLAP * np.diff(edges))


def _spans(
    x: np.ndarray, y: np.ndarray, boxes: np.ndarray, names: list[str]
) -> tuple[np.ndarray, set[int], set[tuple[int, int]]]:
    """Assign each position a unique owner. Higher-scoring spanning cells win conflicts."""
    owner = np.arange((len(y) - 1) * (len(x) - 1)).reshape(len(y) - 1, len(x) - 1)
    occupied = np.zeros_like(owner, dtype=bool)
    headers: set[int] = set()
    projected: set[tuple[int, int]] = set()
    for (x0, t, r, b), name in zip(boxes, names, strict=True):
        if name == "table column header":
            headers.update(_covered(y, t, b).tolist())
            continue
        if name not in ("table spanning cell", "table projected row header"):
            continue
        rows, cols = _covered(y, t, b), _covered(x, x0, r)
        if not len(rows) or not len(cols) or occupied[np.ix_(rows, cols)].any():
            continue
        pos = (int(rows[0]), int(cols[0]))
        if name == "table projected row header":
            projected.add(pos)
        owner[np.ix_(rows, cols)] = owner[pos]
        occupied[np.ix_(rows, cols)] = True
    return owner, headers, projected


def _words(
    x: np.ndarray, y: np.ndarray, owner: np.ndarray, centers: np.ndarray, texts: list[str]
) -> dict[int, list[str]]:
    """Assign text exactly once using its center, preserving the reader's ordering inside a cell."""
    columns = np.searchsorted(x, centers[:, 0], side="right") - 1
    rows = np.searchsorted(y, centers[:, 1], side="right") - 1
    grouped: dict[int, list[str]] = {}
    for row, col, text in zip(rows, columns, texts, strict=True):
        if 0 <= row < owner.shape[0] and 0 <= col < owner.shape[1]:
            grouped.setdefault(int(owner[row, col]), []).append(text)
    return grouped


def _grid(
    structure: DetectionResult,
    origin: tuple[int, int, int, int],
    centers: np.ndarray,
    texts: list[str],
    *,
    rotated: bool,
) -> Table | None:
    left, top, right, bottom = origin
    w, h = right - left, bottom - top
    if rotated:
        w, h = h, w
    boxes = np.clip(arrays.to_numpy(structure.boxes), 0, [w, h, w, h])
    names = [structure.class_names[i] for i in arrays.to_numpy(structure.labels)]
    x = _edges(boxes[[n == "table column" for n in names]][:, (0, 2)])
    y = _edges(boxes[[n == "table row" for n in names]][:, (1, 3)])
    if not x.size or not y.size:
        return None

    def page_box(x0: float, t: float, r: float, b: float) -> _Box:
        if rotated:
            return left + t, bottom - r, left + b, bottom - x0
        return left + x0, top + t, left + r, top + b

    owner, headers, projected = _spans(x, y, boxes, names)
    words = _words(x, y, owner, centers, texts)
    cells = []
    counts = np.bincount(owner.ravel(), minlength=owner.size)
    for i, j in np.ndindex(owner.shape):
        key = i * owner.shape[1] + j
        if owner[i, j] != key:
            continue
        nr = nc = 1
        if counts[key] > 1:
            nr = int(np.count_nonzero(owner[:, j] == key))
            nc = int(counts[key]) // nr
        box = page_box(x[j], y[i], x[j + nc], y[i + nr])
        cells.append(TableCell(i, j, nr, nc, box, " ".join(words.get(key, [])), i in headers or (i, j) in projected))
    return Table(page_box(x[0], y[0], x[-1], y[-1]), rotated, owner.shape, tuple(cells))


def _centers(
    reader: OCRModel | OCRResult | None, crop: torch.Tensor, origin: tuple[int, int, int, int], *, rotated: bool
) -> tuple[np.ndarray, list[str]]:
    if reader is None:
        return np.empty((0, 2)), []
    if isinstance(reader, OCRResult):
        centers = arrays.to_numpy(reader.boxes).mean(axis=1) - origin[:2]
        if rotated:
            centers = np.column_stack((origin[3] - origin[1] - centers[:, 1], centers[:, 0]))
        return centers, reader.texts
    result = cast("OCRResult", reader(crop))
    return arrays.to_numpy(result.boxes).mean(axis=1), result.texts


def _crops(
    page: torch.Tensor, detector: DetectionModel | None, padding: int
) -> list[tuple[tuple[int, int, int, int], bool]]:
    h, w = page.shape[-2:]
    if detector is None:
        return [((0, 0, w, h), False)]
    result = cast("DetectionResult", detector(page))
    crops = []
    for box, label in zip(arrays.to_numpy(result.boxes), arrays.to_numpy(result.labels), strict=True):
        xmin, t, r, b = box
        x0, y0 = max(0, math.floor(xmin) - padding), max(0, math.floor(t) - padding)
        x1, y1 = min(w, math.ceil(r) + padding), min(h, math.ceil(b) + padding)
        if x1 > x0 and y1 > y0:
            crops.append(((x0, y0, x1, y1), result.class_names[label] == "table rotated"))
    return sorted(crops, key=lambda p: (p[0][1], p[0][0]))


def _page(image: ImageLike, padding: int) -> torch.Tensor:
    """Check and normalise a single page without moving an existing tensor to another device."""
    import torch  # noqa: PLC0415 - load only when needed

    if is_batch(image) or isinstance(padding, bool) or not isinstance(padding, int) or padding < 0:
        msg = "extract_tables needs one image and a non-negative integer padding"
        raise InputError(msg)
    source_device = image.device if arrays.is_tensor(image) else torch.device("cpu")
    return to_rgb_batch(image, source_device, keep_uint8=True)[0]


def extract_tables(  # noqa: PLR0913 - one argument per model, crop margin and device
    image: ImageLike,
    *,
    detector: str | DetectionModel | None = "tatr-detection",
    structure: str | DetectionModel = "tatr-structure-v1.1",
    reader: str | OCRModel | OCRResult | None = "ppocrv5-mobile",
    padding: int = 20,
    device: str | torch.device | None = None,
) -> list[Table]:
    """Find tables in a page image, recognise their structure and read their cells.

    Args:
        image: A single page, or a tightly cropped table when detector is None.
        detector: Table detector id, loaded detector or None to skip page detection.
        structure: Table Transformer structure model id or loaded model.
        reader: OCR model id, loaded model, a previous OCRResult in page coordinates or None
            for geometry only. Text lines are assigned by their centers. A line crossing a
            column boundary cannot be split without word-level boxes.
        padding: Extra pixels around detected tables, clipped to the page.
        device: Where to load models supplied by id. Pass loaded models to reuse them across pages.

    Returns:
        Tables ordered by top then left. Detections without both rows and columns are omitted.

    Raises:
        InputError: The image is a batch, padding is invalid or the detector labels are incompatible.
    """
    from fastforks import detection, ocr  # noqa: PLC0415 - task loaders

    page = _page(image, padding)
    # TATR can confidently predict spurious grids on empty scanned pages.
    if page.equal(page[:, :1, :1].expand_as(page)):
        return []
    if isinstance(detector, str):
        detector = detection.load(detector, device=device)
    if detector is not None and detector.class_names != ("table", "table rotated"):
        msg = "the page detector must recognise tables and rotated tables"
        raise InputError(msg)
    crops = _crops(page, detector, padding)
    if not crops:
        return []
    if isinstance(structure, str):
        structure = detection.load(structure, device=device)
    if not {"table row", "table column"}.issubset(structure.class_names):
        msg = "the structure detector needs table row and table column labels"
        raise InputError(msg)
    if isinstance(reader, str):
        reader = ocr.load(reader, device=device)
    tables = []
    for origin, rotated in crops:
        x0, t, r, b = origin
        crop = page[:, t:b, x0:r]
        crop = (crop.rot90(-1, (1, 2)) if rotated else crop).contiguous()
        parts = cast("DetectionResult", structure(crop))
        centers, texts = _centers(reader, crop, origin, rotated=rotated)
        table = _grid(parts, origin, centers, texts, rotated=rotated)
        if table is not None:
            tables.append(table)
    return tables
