"""Document scanner: a photo of a page -> the flat, upright page, its text in reading order, optionally codes and a PDF.

Steps of `scan`: the page outline from a matting model (BiRefNet lite: the page is the salient object) -> the convex
hull of the mask reduced to 4 corners (Visvalingam) and refined by a line fit per side -> perspective rectification
(`_crop.crop_quads`, OpenCV's bicubic warp) -> optional dewarping of curved pages (UVDoc) -> the page turned upright
(PP-LCNet document orientation, 0 / 90 / 180 / 270 degrees) -> optional denoising (NAFNet SIDD) -> OCR (PP-OCRv5) ->
lines grouped by their vertical overlap (one column) -> optional barcodes / QR codes (`scan_codes`, tapirscan) and
binarisation of the output image (adaptive local-mean threshold). `ScannedPage.save("page.pdf")` writes the page
image with an invisible, selectable text layer (a minimal writer of our own: one JPEG, Helvetica).
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
import torch.nn.functional as tf

from fastforks._core.errors import InputError, MissingDependencyError, install_hint
from fastforks._core.image import to_rgb_batch
from fastforks._core.outputs import short_repr
from fastforks.ocr._crop import crop_quads

if TYPE_CHECKING:
    from fastforks._core.image import ImageLike
    from fastforks.classification._api import ClassificationModel
    from fastforks.matting._api import MattingModel
    from fastforks.ocr._api import OCRModel
    from fastforks.restoration._api import RestorationModel

__all__ = ["Code", "ScannedPage", "scan", "scan_codes"]

Mode = Literal["auto", "portable", "kernels"]
Clean = Literal["none", "binarize", "denoise"]

_MASK_SIDE = 1024  # longest side of the page mask the outline is fitted on
_MIN_PAGE = 0.05  # smallest page: share of the photo
_FILL = (0.8, 1.15)  # mask area / quad area of a page (a quadrilateral; rounded corners, slight curls)
_TRIM = 0.1  # the side fits skip this share of each side at both corners
_BIN_OFFSET = 0.06  # binarisation: black below the local mean minus this
_PDF_DPI = 150  # page pixels per inch in the PDF (a 1240 px wide page is A4 wide)


@dataclass(frozen=True)
class Code:
    """A decoded barcode or 2D code.

    Attributes:
        text: The decoded text.
        format: Tapirscan's format identifier (`"QRCode"`, `"EAN13"`, `"Code128"`, ...).
        quad: `[4, 2]` float32 corners `(x, y)` in pixels of the scanned image.
        content: Tapirscan's structured content (`{"kind": "GS1" | "WiFi" | "URL" | ..., "fields": [...]}`) or None
            for plain text.
    """

    text: str
    format: str
    quad: np.ndarray
    content: dict[str, Any] | None

    __repr__ = short_repr

    def as_dict(self) -> dict[str, Any]:
        """JSON-compatible fields."""
        return {"text": self.text, "format": self.format, "quad": self.quad.tolist(), "content": self.content}


@dataclass(frozen=True)
class ScannedPage:
    """Result of `scan`.

    Attributes:
        image: The flat, upright page `[3, h, w]` uint8 RGB on the models' device (binarised with `clean="binarize"`).
        quad: `[4, 2]` float32 page corners `(x, y)` in photo pixels (top-left, top-right, bottom-right, bottom-left
            of the photo as it was taken; the whole photo when no page was found).
        page_found: Whether a page outline was found; False: the whole photo was read as the page.
        rotation: Degrees (0, 90, 180, 270) the rectified page was turned counter-clockwise to be upright.
        text: The text, one line per row of text (words of a row left to right, rows top to bottom).
        lines: One entry per OCR text line in reading order: `text`, `score`, `quad` (corners in page pixels) and
            `row` (index of its line in `text`).
        codes: The codes on the page (`codes=True`), positions in page pixels; None when not scanned.
    """

    image: torch.Tensor
    quad: np.ndarray
    page_found: bool
    rotation: int
    text: str
    lines: list[dict[str, Any]]
    codes: list[Code] | None = None

    __repr__ = short_repr

    def as_dict(self) -> dict[str, Any]:
        """JSON-compatible fields (everything but the image)."""
        return {
            "size": list(self.image.shape[-2:][::-1]),
            "quad": self.quad.tolist(),
            "page_found": self.page_found,
            "rotation": self.rotation,
            "text": self.text,
            "lines": self.lines,
            "codes": None if self.codes is None else [c.as_dict() for c in self.codes],
        }

    def save(self, path: str | Path) -> None:
        """Write `.png` / `.jpg` (the page), `.txt` (the text), `.json` (`as_dict`) or `.pdf` (page + text layer)."""
        from PIL import Image  # noqa: PLC0415 - only the image formats need it

        p = Path(path)
        suffix = p.suffix.lower()
        img = self.image.permute(1, 2, 0).cpu().numpy()
        if suffix in {".png", ".jpg", ".jpeg"}:
            Image.fromarray(img).save(p)
        elif suffix == ".txt":
            p.write_text(self.text + "\n", encoding="utf-8")
        elif suffix == ".json":
            p.write_text(json.dumps(self.as_dict(), ensure_ascii=False), encoding="utf-8")
        elif suffix == ".pdf":
            p.write_bytes(pdf(img, self.lines))
        else:
            msg = f"ScannedPage.save writes .png, .jpg, .txt, .json or .pdf, not {p.name!r}"
            raise InputError(msg)


def scan(  # noqa: PLR0913 - the photo, one argument per step, where the models run
    image: ImageLike,
    *,
    page: str | MattingModel | None = "birefnet-lite",
    dewarp: str | RestorationModel | None = None,
    orientation: str | ClassificationModel | None = "pplcnet-doc-ori",
    clean: Clean | RestorationModel = "none",
    ocr: str | OCRModel | None = "ppocrv5-mobile",
    codes: bool = False,
    mode: Mode = "auto",
    device: str | torch.device | None = None,
) -> ScannedPage:
    """Scan a photo of a document page: find, flatten and turn the page upright, then read it.

    ```python
    from fastforks import ocr

    page = ocr.scan("photo.jpg")
    page.text  # the text, line by line
    page.save("page.pdf")  # the page with a selectable text layer (also .png, .txt, .json)
    ocr.scan("label.jpg", codes=True).codes  # also the barcodes / QR codes on the page (pip install tapirscan)
    ```

    One page per photo, one text column (`text` joins the words of each row left to right; multi-column pages mix
    their columns row by row, `lines` keeps the OCR's own order). The page must be the main object of the photo and
    stand out from the background; its 4 corners may be off-screen only slightly.

    Args:
        image: The photo (path, PIL, numpy HWC, torch CHW; one image).
        page: Matting model id or a loaded `MattingModel` that finds the page (default `birefnet-lite`, MIT). None:
            the photo is the page (already cropped).
        dewarp: Restoration model id or loaded model that flattens curved or folded pages (`"uvdoc"`, MIT); None: the
            page is taken as flat. Slow on large pages; it resamples the page once more.
        orientation: Classification model id or loaded model that turns the page upright (default
            `pplcnet-doc-ori`, Apache-2.0); None: keep it as photographed.
        clean: `"denoise"` (NAFNet SIDD, or a loaded `RestorationModel`) before the OCR, for noisy low-light photos;
            `"binarize"`: the output image black on white (the OCR reads the page before binarisation).
        ocr: OCR model id or a loaded `OCRModel` (default `ppocrv5-mobile`; `ppocrv5-server` reads more accurately);
            None: no text.
        codes: Also decode barcodes and 2D codes on the page (`scan_codes`, needs `pip install tapirscan`).
        mode: Backend of the models loaded from ids.
        device: Device of the models loaded from ids (default: the best available).

    Returns:
        The `ScannedPage`. `page_found` False: no page outline was found and the whole photo was read.

    Raises:
        InputError: A batch instead of one image, an unsupported image, or an unknown `clean`.
        MissingDependencyError: `codes=True` without tapirscan.
    """
    from fastforks import classification, matting, restoration  # noqa: PLC0415 - the task modules, loaded when called
    from fastforks import ocr as ocr_task  # noqa: PLC0415

    if isinstance(clean, str) and clean not in {"none", "binarize", "denoise"}:
        msg = f"clean must be 'none', 'binarize', 'denoise' or a restoration model, got {clean!r}"
        raise InputError(msg)
    loaded: list[Any] = []

    def get(task: Any, m: Any) -> Any:  # noqa: ANN401 - a task module and its model
        if m is None or not isinstance(m, str):
            return m
        out = task.load(m, mode=mode, device=loaded[0].device if loaded else device)
        loaded.append(out)
        return out

    reader = get(ocr_task, ocr)
    finder = get(matting, page)
    flattener = get(restoration, dewarp)
    turner = get(classification, orientation)
    denoiser = get(restoration, "nafnet-sidd" if clean == "denoise" else None if isinstance(clean, str) else clean)
    models = [m for m in (reader, finder, flattener, turner, denoiser) if m is not None]
    dev = models[0].device if models else torch.device(device or "cpu")

    photo = _uint8(image, dev)
    h, w = photo.shape[-2:]
    quad = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    found = False
    if finder is not None and (q := page_quad(finder(photo).alpha)) is not None:
        quad, found = q, True
    sheet = crop_quads(photo, quad[None], [quad_size(quad)])[0] if found else photo
    rotation = 0
    if turner is not None:
        r = turner(sheet)
        rotation = int(r.class_names[int(r.logits.argmax())])
        sheet = torch.rot90(sheet, rotation // 90, (-2, -1))
    if flattener is not None:
        sheet = _to_uint8(flattener(sheet).image)
    if denoiser is not None:
        sheet = _to_uint8(denoiser(sheet).image)
    text, lines = ("", []) if reader is None else reading_order(reader(sheet))
    found_codes = scan_codes(sheet) if codes else None
    out = binarize(sheet) if clean == "binarize" else sheet
    return ScannedPage(out, quad, found, rotation, text, lines, found_codes)


def scan_codes(image: ImageLike, formats: str | list[str] = "common", effort: str = "medium") -> list[Code]:
    """Decode the barcodes and 2D codes (QR, Data Matrix, EAN, Code 128, ...) of an image with tapirscan (on the CPU).

    ```python
    from fastforks import ocr

    for code in ocr.scan_codes("label.jpg"):
        code.text, code.format, code.quad  # "https://...", "QRCode", [4, 2] corners in pixels
    ```

    Args:
        image: The image (path, PIL, numpy HWC, torch CHW; one image).
        formats: Tapirscan's format group (`"retail"`, `"common1D"`, `"common"`: 1D retail / Code 128 / Code 39 /
            ITF plus QR and Data Matrix, `"1D"`, `"2D"`, `"all"`) or a list of format identifiers.
        effort: `"low"`, `"medium"`, `"high"` or `"very-high"`: more effort reads smaller, blurrier codes, slower.

    Returns:
        The decoded codes (empty if none).

    Raises:
        MissingDependencyError: tapirscan is not installed (`pip install tapirscan`).
        InputError: A batch instead of one image, an unsupported image, or unknown `formats` / `effort`.
    """
    try:
        import tapirscan  # noqa: PLC0415 - optional
    except ImportError as err:
        msg = f"scan_codes needs tapirscan (pip install tapirscan): {install_hint('codes')}"
        raise MissingDependencyError(msg) from err
    pixels = _uint8(image, torch.device("cpu")).permute(1, 2, 0).contiguous().numpy()
    try:
        result = tapirscan.scan(pixels, mode=effort, formats=formats)
    except ValueError as err:
        raise InputError(str(err)) from err
    return [
        Code(b.text, str(b.format), np.array([[p.x, p.y] for p in b.polygon], np.float32), b.as_dict()["content"])
        for b in result.barcodes
    ]


def _uint8(image: ImageLike, device: torch.device) -> torch.Tensor:
    """One image as `[3, H, W]` uint8 on `device`."""
    x = to_rgb_batch(image, device, keep_uint8=True)
    if x.shape[0] != 1:
        msg = f"scan one image at a time, got a batch of {x.shape[0]}"
        raise InputError(msg)
    return x[0] if x.dtype == torch.uint8 else _to_uint8(x[0])


def _to_uint8(x: torch.Tensor) -> torch.Tensor:
    return (x.float().clamp(0, 1) * 255).round().to(torch.uint8)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The 2-D cross product (numpy 2 dropped 2-D `np.cross`)."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull of `[N, 2]` points (monotone chain), counter-clockwise in x-right / y-up axes, no collinear ones."""
    p = np.unique(pts, axis=0)
    if len(p) < 3:  # noqa: PLR2004
        return p

    def chain(points: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for q in points:
            while len(out) >= 2 and _cross(out[-1] - out[-2], q - out[-2]) <= 0:  # noqa: PLR2004
                out.pop()
            out.append(q)
        return out

    return np.array(chain(p)[:-1] + chain(p[::-1])[:-1])


def _four(hull: np.ndarray) -> np.ndarray:
    """Visvalingam-Whyatt: drop the vertex spanning the smallest triangle with its neighbours until 4 are left."""
    v = hull.astype(np.float64)
    while len(v) > 4:  # noqa: PLR2004
        prev, nxt = np.roll(v, 1, 0), np.roll(v, -1, 0)
        area = np.abs(_cross(prev - v, nxt - v))
        v = np.delete(v, int(np.argmin(area)), 0)
    return v


def _order(c: np.ndarray) -> np.ndarray:
    """Corners clockwise on screen (y down), starting at the top-left one (smallest x + y)."""
    centre = c.mean(0)
    c = c[np.argsort(np.arctan2(c[:, 1] - centre[1], c[:, 0] - centre[0]))]
    return np.roll(c, -int(np.argmin(c[:, 0] + c[:, 1])), 0)


def _refine(corners: np.ndarray, edge: np.ndarray, pixel: float) -> np.ndarray:
    """Corners from a total-least-squares line per side through the mask edge pixels near it.

    Each line moves out by half a mask pixel (edge pixel centres lie inside the outline); a side with too few pixels
    keeps its first estimate.
    """
    centre = corners.mean(0)
    lines = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        d = b - a
        length = float(np.hypot(*d))
        u = d / length
        n = np.array([-u[1], u[0]])
        rel = edge - a
        t, dist = rel @ u / length, rel @ n
        near = edge[(np.abs(dist) < max(3 * pixel, 0.02 * length)) & (t > _TRIM) & (t < 1 - _TRIM)]
        if len(near) >= 10:  # noqa: PLR2004
            mean = near.mean(0)
            u = np.linalg.eigh(np.cov((near - mean).T))[1][:, -1]
            a = mean
        n = np.array([-u[1], u[0]])
        n = n if n @ (a - centre) > 0 else -n
        lines.append((a + n * pixel / 2, u))
    out = []
    for k in range(4):
        (p, u), (q, v) = lines[k - 1], lines[k]
        m = np.array([u, -v]).T
        if abs(np.linalg.det(m)) < 1e-6:  # noqa: PLR2004 - parallel neighbours: keep the estimate
            out.append(corners[k])
            continue
        s = np.linalg.solve(m, q - p)
        out.append(p + s[0] * u)
    return np.array(out)


def page_quad(alpha: torch.Tensor) -> np.ndarray | None:
    """The 4 page corners `[4, 2]` float32 (photo pixels, `_order`) of a page mask `[H, W]` in `[0, 1]`, or None.

    None: the mask covers less than `_MIN_PAGE` of the photo or is not a quadrilateral (its area is not within
    `_FILL` of the fitted quad's area).
    """
    h, w = alpha.shape[-2:]
    s = max(1, math.ceil(max(h, w) / _MASK_SIDE))
    a = alpha.reshape(1, 1, h, w).float()
    m = (tf.avg_pool2d(a, s, ceil_mode=True) if s > 1 else a)[0, 0].cpu().numpy() > 0.5  # noqa: PLR2004
    if m.mean() < _MIN_PAGE:
        return None
    pad = np.pad(m, 1)
    inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    ys, xs = np.nonzero(m & ~inner)
    hull = _hull(np.stack([xs, ys], 1))
    if len(hull) < 4:  # noqa: PLR2004
        return None
    to_photo = lambda p: (p + 0.5) * s - 0.5  # noqa: E731 - mask pixel centres -> photo pixels
    corners = _refine(_order(to_photo(_four(hull))), to_photo(np.stack([xs, ys], 1).astype(np.float64)), s)
    x, y = corners.T
    area = 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))
    if not area or not _FILL[0] <= m.sum() * s * s / area <= _FILL[1]:
        return None
    return _order(corners).astype(np.float32)


def quad_size(quad: np.ndarray) -> tuple[int, int]:
    """Rectified size `(h, w)`: the longer of each pair of opposite sides."""
    side = lambda i, j: float(np.hypot(*(quad[i] - quad[j])))  # noqa: E731
    return max(1, round(max(side(3, 0), side(2, 1)))), max(1, round(max(side(1, 0), side(2, 3))))


def reading_order(result: Any) -> tuple[str, list[dict[str, Any]]]:  # noqa: ANN401 - an OCRResult
    """Rows of text from an `OCRResult`: lines whose vertical extents overlap by half of a line's height share a row.

    Returns:
        The text (rows top to bottom, each left to right) and the `ScannedPage.lines` entries in that order.
    """
    boxes = result.boxes.cpu().numpy().reshape(-1, 4, 2)
    scores = result.scores.cpu().tolist()
    y0, y1, x0 = boxes[..., 1].min(1), boxes[..., 1].max(1), boxes[..., 0].min(1)
    rows: list[list[int]] = []
    span = (0.0, 0.0)
    for i in np.argsort((y0 + y1) / 2, kind="stable").tolist():
        if rows and min(y1[i], span[1]) - max(y0[i], span[0]) > 0.5 * (y1[i] - y0[i]):
            rows[-1].append(i)
            span = (min(span[0], y0[i]), max(span[1], y1[i]))
        else:
            rows.append([i])
            span = (float(y0[i]), float(y1[i]))
    lines: list[dict[str, Any]] = []
    text = []
    for r, row in enumerate(rows):
        row.sort(key=lambda i: x0[i])
        text.append(" ".join(result.texts[i] for i in row if result.texts[i]))
        lines += [{"text": result.texts[i], "score": scores[i], "quad": boxes[i].tolist(), "row": r} for i in row]
    return "\n".join(text), lines


def binarize(page: torch.Tensor) -> torch.Tensor:
    """`[3, h, w]` uint8 -> black on white: gray below its local mean (window: 1/40 of the page) - `_BIN_OFFSET`."""
    gray = (page.float() / 255 * torch.tensor([0.299, 0.587, 0.114], device=page.device)[:, None, None]).sum(0)
    k = max(15, min(page.shape[-2:]) // 40) | 1
    mean = tf.avg_pool2d(gray[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
    return ((gray > mean - _BIN_OFFSET).to(torch.uint8) * 255).expand(3, -1, -1).contiguous()


def _pdf_text(s: str) -> bytes:
    raw = s.encode("cp1252", errors="replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def pdf(image: np.ndarray, lines: list[dict[str, Any]], dpi: int = _PDF_DPI) -> bytes:
    """A one-page PDF: the `[h, w, 3]` uint8 image (JPEG) and each line's text invisible over its box.

    Render mode 3, Helvetica (WinAnsi: other characters become `?`), stretched to the box width: selectable and
    searchable.
    """
    from PIL import Image  # noqa: PLC0415 - only the PDF and image saves need it

    h, w = image.shape[:2]
    k = 72 / dpi
    pw, ph = w * k, h * k
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=90)
    jpeg = buf.getvalue()
    ops = [f"q {pw:.2f} 0 0 {ph:.2f} 0 0 cm /Im0 Do Q BT 3 Tr".encode()]
    for line in lines:
        if not line["text"].strip():
            continue
        q = np.asarray(line["quad"], np.float64)
        (x0, y0), (x1, y1) = q.min(0), q.max(0)
        size = max((y1 - y0) * k, 1.0)
        stretch = 100 * (x1 - x0) * k / (0.5 * size * len(line["text"]))  # Helvetica: about 0.5 em per character
        pos = f"/F1 {size:.2f} Tf {stretch:.1f} Tz 1 0 0 1 {x0 * k:.2f} {ph - y1 * k + 0.2 * size:.2f} Tm ("
        ops.append(pos.encode() + _pdf_text(line["text"]) + b") Tj")
    content = b"\n".join([*ops, b"ET"])
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2f} {ph:.2f}] /Resources << /XObject << /Im0 5 0 R >>"
        " /Font << /F1 6 0 R >> >> /Contents 4 0 R >>".encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8"
        b" /Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream" % (w, h, len(jpeg), jpeg),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)
