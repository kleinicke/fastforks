"""Nodes of the document scanner (`ocr.scan`) and the barcode / 2D-code reader (`ocr.scan_codes`, tapirscan)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as tf

from fastforks import ocr

from . import convert
from .nodes import _Node, _out_device, each
from .nodes_pipelines import _Pipeline

# the scanner's helper models (MIT / MIT / Apache-2.0 / MIT: in both packs), as the library's defaults
FINDER, FLATTENER, TURNER, DENOISER = "birefnet-lite", "uvdoc", "pplcnet-doc-ori", "nafnet-sidd"
CLEAN = ["none", "binarize", "denoise"]
FORMATS = ["common", "extended", "all", "1D", "2D", "retail", "postal"]
EFFORT = ["low", "medium", "high"]
_CODES_TIP = "Also decode barcodes and QR / Data Matrix codes on the page (needs pip install tapirscan)."


def _resized(page: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """A uint8 page `[3, h, w]` as floats in `[0, 1]` at `size`."""
    x = page.float().div(255)[None]
    if tuple(x.shape[-2:]) != size:
        x = tf.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return x[0]


class ScanDocument(_Pipeline):
    """A photo of a page -> the flat, upright page, its text and the lines with positions."""

    DESCRIPTION = (
        "Scans photos of document pages: finds the page (BiRefNet lite), rectifies its perspective, optionally"
        " flattens curved pages (UVDoc), turns it upright (PP-LCNet document orientation), optionally denoises it"
        " (NAFNet) or makes it black on white, and reads it (the OCR model). One page per photo, one text column. A"
        " photo without a recognisable page is read whole (page_found false in the JSON). Pages of a batch are scaled"
        " to the first page's size in the IMAGE output; the JSON has each page's own size."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("page", "text", "scan")
    OUTPUT_TOOLTIPS = (
        "The rectified, upright pages.",
        "The text, one line per row of text; pages separated by a blank line.",
        "JSON per page: page corners in the photo, rotation, lines (text, score, quad in page pixels), codes.",
    )
    TASK = "ocr"
    DEFAULT = "ppocrv6-small"  # the library's default (Apache-2.0)
    NAME = "Scan document"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Photos of document pages (each scanned on its own)."}),
                **cls._common(),
                "find_page": (
                    "BOOLEAN",
                    {"default": True, "tooltip": f"Find the page outline ({FINDER}); off: the photo is the page."},
                ),
                "dewarp": ("BOOLEAN", {"default": False, "tooltip": f"Flatten curved or folded pages ({FLATTENER})."}),
                "fix_rotation": (
                    "BOOLEAN",
                    {"default": True, "tooltip": f"Turn the page upright, 0/90/180/270 degrees ({TURNER})."},
                ),
                "clean": (
                    CLEAN,
                    {
                        "default": "none",
                        "tooltip": f"denoise: {DENOISER} before reading (noisy low-light photos); binarize: the page"
                        " output black on white (the OCR reads the page before it).",
                    },
                ),
                "codes": ("BOOLEAN", {"default": False, "tooltip": _CODES_TIP}),
            }
        }

    def run(  # noqa: PLR0913 - the photos, the model and one switch per step
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        find_page: bool,
        dewarp: bool,
        fix_rotation: bool,
        clean: str,
        codes: bool,
    ) -> tuple[torch.Tensor, str, str]:
        """Scan every photo."""
        reader = self._load(model, backend, dtype)
        helper = lambda on, mid: self._load(mid, backend, "auto") if on else None  # noqa: E731
        finder, flattener, turner = helper(find_page, FINDER), helper(dewarp, FLATTENER), helper(fix_rotation, TURNER)
        cleaner: Any = helper(clean == "denoise", DENOISER) or clean  # NAFNet, or the mode string
        maps = convert.Batch(image.shape[0], _out_device())
        sizes: list[tuple[int, ...]] = []  # the first page's size: one IMAGE batch

        def one(i: int) -> tuple[str, dict[str, Any]]:
            p = ocr.scan(
                convert.frame(image, i, reader.device),
                page=finder,
                dewarp=flattener,
                orientation=turner,
                clean=cleaner,
                ocr=reader,
                codes=codes,
            )
            sizes.append(tuple(p.image.shape[-2:]))
            maps.add(_resized(p.image, sizes[0]))
            return p.text, p.as_dict()

        pages = each(image.shape[0], one)
        return maps.result(), "\n\n".join(text for text, _ in pages), convert.to_json([d for _, d in pages])


class ExtractTables(_Pipeline):
    """Read tables in page order with Table Transformer and a selectable OCR model."""

    NAME = "Extract tables"
    DESCRIPTION = (
        "Detect tables on each page, recognise rows and columns, and read cell text. "
        "For images already cropped to a single table, turn off page detection."
    )
    TASK = "ocr"
    DEFAULT = "ppocrv6-small"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("csv", "html", "tables")
    OUTPUT_TOOLTIPS = (
        "CSV for each table, separated by a blank line. Merged cells have text at the top left.",
        "HTML tables including headers and merged cells.",
        "JSON grouped by page, with table and cell boxes in original pixels, row and column spans and text.",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """Page batch, OCR settings and a switch for single-table crops."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Document pages or cropped tables, in reading order."}),
                **cls._common(),
                "detect": ("BOOLEAN", {"default": True, "tooltip": "Find tables on each page with tatr-detection."}),
                "padding": (
                    "INT",
                    {"default": 20, "min": 0, "max": 512, "tooltip": "Extra pixels around detected tables."},
                ),
            },
        }

    def run(  # noqa: PLR0913 - ComfyUI inputs
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, detect: bool, padding: int
    ) -> tuple[str, str, str]:
        """Reuse the loaded models for all pages, preserving empty pages in the structured output."""
        reader = self._load(model, backend, dtype)
        detector = self._load("tatr-detection", backend, "auto") if detect else None
        structure = self._load("tatr-structure-v1.1", backend, "auto")
        pages = each(
            image.shape[0],
            lambda i: ocr.extract_tables(
                convert.frame(image, i, reader.device),
                reader=reader,
                detector=detector,
                structure=structure,
                padding=padding,
            ),
        )
        tables = [t for page in pages for t in page]
        csv = "\r\n\r\n".join(t.to_csv().removesuffix("\r\n") for t in tables)
        html = "\n".join(t.to_html() for t in tables)
        return csv, html, convert.to_json([[asdict(t) for t in page] for page in pages])


class ScanCodes(_Node):
    """Barcodes and 2D codes in an image: their values, formats and outlines (tapirscan, on the CPU)."""

    DESCRIPTION = (
        "Decodes barcodes and 2D codes (QR, Data Matrix, Aztec, PDF417, EAN / UPC, Code 128, Code 39, ITF, ...) with"
        " tapirscan on the CPU, also rotated and in perspective. Needs pip install tapirscan."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("preview", "codes", "first")
    OUTPUT_TOOLTIPS = (
        "The images with the codes outlined in green.",
        "JSON per image: text, format, quad ([x, y] corners in pixels) and parsed content (URL, WiFi, GS1, ...).",
        "The text of the first code found (empty if none).",
    )
    NO_MODEL = "it decodes barcodes and 2D codes with tapirscan"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The images to search for codes."}),
                "formats": (
                    FORMATS,
                    {
                        "default": "common",
                        "tooltip": "Formats to look for: common (QR, Data Matrix, EAN / UPC, Code 128 / 39, ITF),"
                        " extended (also tickets, ID cards, parcels), its 1D or 2D half, retail (EAN / UPC), postal or"
                        " all 40, some without a check digit. Fewer formats: faster.",
                    },
                ),
                "effort": (
                    EFFORT,
                    {"default": "medium", "tooltip": "More effort reads smaller, blurrier codes, slower."},
                ),
                "line_width": ("INT", {"default": 3, "min": 1, "max": 32, "tooltip": "Outline width in pixels."}),
            }
        }

    def run(self, *, image: torch.Tensor, formats: str, effort: str, line_width: int) -> tuple[torch.Tensor, str, str]:
        """Decode the codes of every image."""

        def one(i: int) -> tuple[list[ocr.Code], torch.Tensor]:
            img = convert.frame(image, i, torch.device("cpu"))
            found = ocr.scan_codes(img, formats=formats, effort=effort)
            quads = torch.from_numpy(np.stack([c.quad for c in found])) if found else torch.zeros(0, 4, 2)
            return found, convert.draw_quads(img, quads, width=line_width)

        out = each(image.shape[0], one)
        first = next((c.text for found, _ in out for c in found), "")
        codes = convert.to_json([[c.as_dict() for c in found] for found, _ in out])
        return convert.to_image([shown for _, shown in out], _out_device()), codes, first


NODES = (
    ("ScanDocument", ScanDocument, "Scan document ({pack})"),
    ("ExtractTables", ExtractTables, "Extract tables ({pack})"),
    ("ScanCodes", ScanCodes, "Scan codes ({pack})"),
)
