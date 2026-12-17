"""Text recognition (OCR): `load(model_id)` returns a callable `OCRModel` producing an `OCRResult` per image.

Detector + recogniser pipelines (PP-OCRv5: text lines of any orientation, Chinese / English / Japanese and more) and
recognisers of single text-line crops (PARSeq: English).

```python
from fastforks import ocr

model = ocr.load("ppocrv5-server")
result = model("receipt.jpg")
result.texts  # ["TOTAL", "12.50", ...], reading order (top to bottom, then left to right)
result.boxes  # [N, 4, 2] float32 quads (x, y) in input pixels, clockwise from the top-left corner
result.scores  # [N] float32 mean character confidence
ocr.load("parseq")("word.png").texts[0]  # a recogniser reads the whole image as one text line
tables = ocr.extract_tables("report.png")  # boxes, rows, columns, headers and merged cells
if tables:
    print(tables[0].to_csv())  # or .to_html() to preserve merged cells
ocr.scan("photo.jpg").save("page.pdf")  # document scanner: page found, flattened, upright, read; PDF with text
ocr.scan_codes("label.jpg")  # barcodes and QR codes (tapirscan, optional: pip install tapirscan)
```
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.ocr._api import OCRModel, OCRResult, list_models, load, model_card
from fastforks.ocr._scan import Code, ScannedPage, scan, scan_codes
from fastforks.ocr._tables import Table, TableCell, extract_tables

__all__ = [
    "Code",
    "OCRModel",
    "OCRResult",
    "ScannedPage",
    "Table",
    "TableCell",
    "extract_tables",
    "list_models",
    "load",
    "model_card",
    "scan",
    "scan_codes",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
