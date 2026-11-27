"""`ocr.scan` (document scanner) and `ocr.scan_codes` (tapirscan) on synthetic pages and codes, with stub models."""

from __future__ import annotations

import re
import sys
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from fastforks import ocr
from fastforks._core.errors import InputError, MissingDependencyError
from fastforks.ocr import _scan as scan_mod

QUAD = np.array([[70, 40], [250, 62], [236, 300], [52, 280]], np.float32)  # TL, TR, BR, BL of a tilted page


def _mask(h: int = 320, w: int = 300, quad: np.ndarray = QUAD) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(quad * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m


@pytest.mark.parametrize("roll", [0, 1, 2])
def test_page_quad_finds_the_corners(roll: int) -> None:
    """The fitted corners are within a pixel of the drawn page, ordered from the top-left one whatever the start."""
    quad = np.roll(QUAD, roll, 0)
    got = scan_mod.page_quad(torch.from_numpy(_mask(quad=quad)).float())
    assert got is not None
    assert np.abs(got - QUAD).max() < 1.0
    want = scan_mod.quad_size(QUAD)  # (h, w): the longer opposite sides, (241, 185)
    assert all(abs(a - b) <= 1 for a, b in zip(scan_mod.quad_size(got), want, strict=True))


def test_page_quad_rejects_small_and_non_quad_masks() -> None:
    """No page: a speck, or a disc (not a quadrilateral)."""
    assert scan_mod.page_quad(torch.zeros(100, 100)) is None
    disc = np.zeros((200, 200), np.uint8)
    cv2.circle(disc, (100, 100), 80, 1, -1)
    assert scan_mod.page_quad(torch.from_numpy(disc).float()) is None


def _ocr_result(boxes: list[list[float]], texts: list[str]) -> SimpleNamespace:
    quads = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]] for x0, y0, x1, y1 in boxes]
    return SimpleNamespace(
        boxes=torch.tensor(quads, dtype=torch.float32).reshape(-1, 4, 2),
        texts=texts,
        scores=torch.full((len(texts),), 0.9),
    )


def test_reading_order_groups_rows() -> None:
    """Boxes overlapping vertically by half a line height share a row, left to right; rows go top to bottom."""
    r = _ocr_result(
        [[120, 12, 200, 30], [10, 10, 100, 30], [10, 50, 90, 70], [100, 54, 150, 72]], ["world", "hello", "a", "b"]
    )
    text, lines = scan_mod.reading_order(r)
    assert text == "hello world\na b"
    assert [ln["row"] for ln in lines] == [0, 0, 1, 1]
    assert lines[0]["quad"][0] == [10.0, 10.0]
    assert scan_mod.reading_order(_ocr_result([], [])) == ("", [])


def test_binarize_black_text_on_white() -> None:
    """A dark stroke on a shaded page: black stroke, white paper on both the light and the dark side."""
    page = torch.linspace(150, 250, 120).expand(3, 80, 120).clone()
    page[:, 38:42, 20:100] = 40
    out = scan_mod.binarize(page.round().to(torch.uint8))
    assert out.dtype == torch.uint8
    assert out.shape == (3, 80, 120)
    assert (out[:, 39, 30:90] == 0).all()
    assert (out[:, 10] == 255).all()


def test_pdf_has_the_text_layer_and_valid_offsets() -> None:
    """The writer's xref offsets point at the objects; the text is in the content stream, escaped."""
    img = np.full((60, 80, 3), 255, np.uint8)
    data = scan_mod.pdf(img, [{"text": "Total (EUR) 12\\5", "quad": [[5, 5], [70, 5], [70, 20], [5, 20]]}])
    assert data.startswith(b"%PDF-1.4")
    assert data.endswith(b"%%EOF\n")
    assert b"(Total \\(EUR\\) 12\\\\5) Tj" in data
    assert b"/Filter /DCTDecode" in data
    xref = int(re.search(rb"startxref\n(\d+)", data)[1])  # ty: ignore[not-subscriptable]
    assert data[xref:].startswith(b"xref")
    offsets = [int(o) for o in re.findall(rb"(\d{10}) 00000 n", data)]
    assert [data[o:].split(b" ", 1)[0] for o in offsets] == [str(i).encode() for i in range(1, 7)]


class _Stub:
    device = torch.device("cpu")

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __call__(self, x: Any) -> Any:
        return self.fn(x)


def test_scan_runs_the_steps(tmp_path: Any) -> None:
    """Page found by the matting stub, rectified, turned by the orientation stub, read; save writes every format."""
    photo = np.full((320, 300, 3), 60, np.uint8)
    photo[_mask() > 0] = 230
    finder = _Stub(lambda _x: SimpleNamespace(alpha=torch.from_numpy(_mask()).float()))
    seen: list[tuple[int, ...]] = []
    logits = torch.tensor([0.0, 5.0, 0.0, 0.0])
    turner = _Stub(
        lambda x: seen.append(tuple(x.shape)) or SimpleNamespace(logits=logits, class_names=("0", "90", "180", "270"))
    )
    reader = _Stub(lambda x: _ocr_result([[10, 10, 60, 30]], [f"{x.shape[-2]}x{x.shape[-1]}"]))
    page = ocr.scan(photo, page=finder, orientation=turner, ocr=reader)
    assert page.page_found
    assert np.abs(page.quad - QUAD).max() < 1.0
    h, w = scan_mod.quad_size(page.quad)
    assert seen == [(3, h, w)]
    assert page.rotation == 90
    assert page.image.shape == (3, w, h)  # turned counter-clockwise
    assert page.image.dtype == torch.uint8
    assert page.image.float().mean() > 200  # the paper, not the table
    assert page.text == f"{w}x{h}"
    assert page.codes is None
    for suffix in ("png", "txt", "json", "pdf"):
        page.save(tmp_path / f"p.{suffix}")
    assert (tmp_path / "p.txt").read_text() == f"{w}x{h}\n"
    with pytest.raises(InputError, match="save writes"):
        page.save(tmp_path / "p.docx")
    plain = ocr.scan(photo, page=None, orientation=None, ocr=None, clean="binarize")
    assert not plain.page_found
    assert plain.image.shape == (3, 320, 300)
    assert set(plain.image.unique().tolist()) <= {0, 255}
    with pytest.raises(InputError, match="clean"):
        ocr.scan(photo, page=None, orientation=None, ocr=None, clean="sharpen")  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="one image"):
        ocr.scan(np.zeros((2, 32, 32, 3), np.uint8), page=None, orientation=None, ocr=None)


def test_scan_codes_needs_tapirscan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without tapirscan: a MissingDependencyError naming the pip command."""
    monkeypatch.setitem(sys.modules, "tapirscan", None)
    with pytest.raises(MissingDependencyError, match="pip install tapirscan"):
        ocr.scan_codes(np.zeros((32, 32, 3), np.uint8))


def _ean13(digits: str, module: int = 3, height: int = 90) -> np.ndarray:
    """An EAN-13 symbol (12 digits + check digit), white quiet zones, as a `[H, W, 3]` uint8 image."""
    l_code = [
        "0001101",
        "0011001",
        "0010011",
        "0111101",
        "0100011",
        "0110001",
        "0101111",
        "0111011",
        "0110111",
        "0001011",
    ]
    g_code = [c.translate(str.maketrans("01", "10"))[::-1] for c in l_code]
    r_code = [c.translate(str.maketrans("01", "10")) for c in l_code]
    parity = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]
    d = [int(c) for c in digits]
    d.append((10 - sum(v * (3 if i % 2 else 1) for i, v in enumerate(d)) % 10) % 10)
    left = "".join((l_code if p == "L" else g_code)[v] for p, v in zip(parity[d[0]], d[1:7], strict=True))
    bits = "101" + left + "01010" + "".join(r_code[v] for v in d[7:]) + "101"
    row = np.repeat(np.array([0 if b == "1" else 255 for b in "0" * 11 + bits + "0" * 11], np.uint8), module)
    return np.repeat(np.tile(row, (height, 1))[..., None], 3, 2)


def _qr(text: str, module: int = 6) -> np.ndarray:
    code = cv2.QRCodeEncoder.create().encode(text)
    img = cv2.resize(code, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)
    return np.repeat(np.pad(img, 4 * module, constant_values=255)[..., None], 3, 2)


def _warps(img: np.ndarray) -> list[np.ndarray]:
    """Upright, turned 90 degrees, rotated 30 degrees and perspective-warped, on a white canvas."""
    h, w = img.shape[:2]
    canvas = np.full((h + w, h + w, 3), 255, np.uint8)
    canvas[w // 2 : w // 2 + h, h // 2 : h // 2 + w] = img
    size = canvas.shape[1::-1]
    rot = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), 30, 1)
    s = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
    d = s + np.float32([[0.12, 0.05], [-0.05, 0.0], [-0.1, -0.08], [0.03, -0.02]]) * size[0]
    persp = cv2.getPerspectiveTransform(s, d)
    return [
        img,
        np.ascontiguousarray(np.rot90(img)),
        cv2.warpAffine(canvas, rot, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)),
        cv2.warpPerspective(canvas, persp, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)),
    ]


@pytest.mark.parametrize(
    ("kind", "value"), [("QRCode", "https://fastforks.dev/scan?id=42"), ("EAN13", "4006381333931")]
)
def test_scan_codes_reads_turned_and_warped_codes(kind: str, value: str) -> None:
    """Generated QR / EAN-13 codes are decoded upright, turned, rotated and perspective-warped, with their quads."""
    pytest.importorskip("tapirscan")
    img = _qr(value) if kind == "QRCode" else _ean13(value[:12])
    for i, warped in enumerate(_warps(img)):
        codes = ocr.scan_codes(warped)
        assert [(c.text, c.format) for c in codes] == [(value, kind)], i
        assert codes[0].quad.shape == (4, 2)
        assert codes[0].as_dict()["quad"] == codes[0].quad.tolist()
    with pytest.raises(InputError, match="format"):
        ocr.scan_codes(img, formats="bogus")
