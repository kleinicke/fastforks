"""Page-space geometry, OCR reuse and serialisation of table predictions."""

from __future__ import annotations

import csv
import io
from typing import cast

import numpy as np
import pytest
import torch

from fastforks import Backend, InputError, ocr
from fastforks.detection import DetectionModel, DetectionResult

_COLUMNS = (
    "table",
    "table column",
    "table row",
    "table column header",
    "table projected row header",
    "table spanning cell",
)
_PAGES = ("table", "table rotated")
_DEVICE = Backend("portable", "cpu", "float32")
_GRID = [
    (1, [50, 0, 100, 60]),
    (1, [0, 0, 50, 60]),
    (2, [0, 30, 100, 60]),
    (2, [0, 0, 100, 30]),
    (2, [0, 1, 100, 29]),
    (3, [0, 0, 100, 30]),
    (5, [0, 0, 100, 30]),
]


def detector(predictions, labels=_COLUMNS) -> DetectionModel:
    class Detector:
        class_names = labels

        def __call__(self, _image):
            return DetectionResult(
                boxes=torch.tensor([p[1] for p in predictions], dtype=torch.float32).reshape(-1, 4),
                labels=torch.tensor([p[0] for p in predictions], dtype=torch.long),
                scores=torch.ones(len(predictions)),
                masks=None,
                class_names=labels,
                model="test",
                backend=_DEVICE,
            )

    return cast("DetectionModel", Detector())


def words(points, texts):
    boxes = torch.tensor(points, dtype=torch.float32).reshape(-1, 1, 2).expand(-1, 4, -1)
    return ocr.OCRResult(boxes, texts, torch.ones(len(texts)), "test", _DEVICE)


def test_crop_and_reuse_page_ocr():
    page = np.zeros((120, 140, 3), dtype=np.uint8)
    page[45, 50] = 255
    reader = words([(1, 1), (35, 40), (86, 40), (45, 70), (90, 70)], ["outside", "A", "& B", "1,2", "<3"])
    (table,) = ocr.extract_tables(
        page, detector=detector([(0, [20, 25, 120, 85])], _PAGES), structure=detector(_GRID), reader=reader, padding=0
    )
    assert table.box == (20, 25, 120, 85)
    assert table.cells[0].header
    assert table.cells[0].colspan == 2
    assert table.rows == [["A & B", ""], ["1,2", "<3"]]
    assert list(csv.reader(io.StringIO(table.to_csv()))) == table.rows
    assert (
        table.to_html() == '<table><tr><th colspan="2">A &amp; B</th></tr><tr><td>1,2</td><td>&lt;3</td></tr></table>'
    )


def test_rotated_page_coordinates():
    reader = words([(25, 50), (55, 100), (55, 50)], ["Title", "A", "B"])
    (table,) = ocr.extract_tables(
        torch.eye(150, 100),
        detector=detector([(1, [10, 25, 70, 125])], _PAGES),
        structure=detector(_GRID),
        reader=reader,
        padding=0,
    )
    assert table.rotated
    assert table.box == (10, 25, 70, 125)
    assert table.rows == [["Title", ""], ["A", "B"]]
    assert table.cells[1].box == (40, 75, 70, 125)


def test_no_text_and_overlapping_spans():
    grid = [*_GRID[:4], (5, [0, 0, 50, 60]), (5, [0, 0, 100, 30]), (4, [50, 30, 100, 60])]
    (table,) = ocr.extract_tables(torch.eye(60, 100), detector=None, structure=detector(grid), reader=None)
    assert table.rows == [["", ""], ["", ""]]
    assert len(table.cells) == 3
    assert table.cells[0].rowspan == 2
    assert table.cells[-1].header
    assert '<td rowspan="2"></td>' in table.to_html()


def test_no_table_does_not_load_readers():
    image = np.zeros((80, 110, 3), dtype=np.uint8)
    image[0, 0] = 1
    assert ocr.extract_tables(image, detector=detector([], _PAGES)) == []
    assert ocr.extract_tables(image, detector=None, structure=detector([]), reader=None) == []
    with pytest.raises(InputError, match="padding"):
        ocr.extract_tables(image, padding=-1)
    with pytest.raises(InputError, match="one image"):
        ocr.extract_tables(image[None])
    with pytest.raises(InputError, match="structure"):
        ocr.extract_tables(image, detector=None, structure=detector([], _PAGES))


def test_uniform_pages_skip_model_loading():
    assert ocr.extract_tables(np.full((40, 100, 3), 255, dtype=np.uint8)) == []
    assert ocr.extract_tables(torch.tensor([0.1, 0.4, 0.8])[:, None, None].expand(3, 40, 100)) == []
