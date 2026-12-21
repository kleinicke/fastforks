"""Large-image windows and tile merging without model weights."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks import Backend, InputError
from fastforks._core import arrays
from fastforks.detection import DetectionModel, DetectionResult
from fastforks.detection._tiles import merge, windows


@pytest.mark.parametrize("tensor", [False, True])
def test_windows_cover_image_without_padding(tensor: bool) -> None:  # noqa: FBT001 - parametrized
    image = np.arange(10 * 17 * 3, dtype=np.uint8).reshape(10, 17, 3)
    source = torch.from_numpy(image).permute(2, 0, 1) if tensor else image
    parts = list(windows(source, 8, 0.25, 0.15))
    assert [(x, y) for x, y, _ in parts] == [(x, y) for y in (0, 2) for x in (0, 6, 9)]
    for x, y, view in parts:
        crop = view.permute(1, 2, 0).numpy() if tensor else view
        assert np.shares_memory(crop, image)
        np.testing.assert_array_equal(crop, image[y : y + 8, x : x + 8])


def test_small_image_and_no_overlap() -> None:
    image = np.zeros((5, 16, 3), dtype=np.uint8)
    assert [(x, y, tile.shape) for x, y, tile in windows(image, 8, 0, 0)] == [
        (0, 0, (5, 8, 3)),
        (8, 0, (5, 8, 3)),
    ]
    assert [tile.shape for _, _, tile in windows(image, 20, 0.05, 0.15)] == [image.shape]
    with pytest.raises(InputError, match="single image"):
        list(windows(image[None], 8, 0.05, 0.15))


@pytest.mark.parametrize("args", [(0, 0, 0), (False, 0, 0), (5, 1, 0), (5, -0.1, 0), (5, 0, np.nan), (5, 0, 1.1)])
def test_bad_windows(args) -> None:
    with pytest.raises(InputError):
        list(windows(np.zeros((8, 9, 3), dtype=np.uint8), *args))


@pytest.mark.parametrize("host", [False, True])
def test_merge_suppresses_only_same_class_and_preserves_input(host: bool) -> None:  # noqa: FBT001 - parametrized
    if not host:
        pytest.importorskip("torchvision")

    def result(boxes, scores, labels):
        return DetectionResult(
            boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            scores=torch.tensor(scores),
            labels=torch.tensor(labels, dtype=torch.int64),
            masks=None,
            class_names=("tree", "bird"),
            model="test",
            backend=Backend("portable", "cpu", "float32"),
        )

    a = result([[7, 3, 10, 6], [1, 2, 3, 4]], [0.8, 0.7], [0, 0])
    b = result([[1, 1, 4, 4], [1, 1, 4, 4]], [0.9, 0.85], [0, 1])
    empty = result([], [], [])
    if host:
        a, b, empty = (arrays.convert(r, "numpy") for r in (a, b, empty))
    assert merge([(0, 0, a)], 0.15) is a
    assert len(merge([(0, 0, empty), (6, 2, empty)], 0.15)) == 0
    out = merge([(0, 0, a), (6, 2, b), (20, 20, empty)], 0.15)
    np.testing.assert_array_equal(out.boxes, [[7, 3, 10, 6], [7, 3, 10, 6], [1, 2, 3, 4]])
    np.testing.assert_allclose(out.scores, [0.9, 0.85, 0.7])
    assert out.labels.tolist() == [0, 1, 0]
    assert b.boxes[0].tolist() == [1, 1, 4, 4]


def test_tiled_call_preserves_query_names_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torchvision")
    model = object.__new__(DetectionModel)
    monkeypatch.setattr(model, "_runner", SimpleNamespace(open_vocabulary=True, uint8_input=True), raising=False)
    monkeypatch.setattr(model, "variant", SimpleNamespace(outputs=("boxes", "labels", "scores")), raising=False)
    monkeypatch.setattr(model, "card", SimpleNamespace(task="detection", option_min={}, option_max={}), raising=False)
    model.device = torch.device("cpu")
    monkeypatch.setattr(model, "_min_size", 1, raising=False)
    monkeypatch.setattr(model, "options", {}, raising=False)
    seen = []

    def detect(x, threshold, options, names):
        seen.append((x.shape, threshold, names))
        return DetectionResult(
            boxes=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            scores=torch.tensor([0.6]),
            labels=torch.tensor([0]),
            masks=None,
            class_names=names,
            model="test",
            backend=Backend("portable", "cpu", "float32"),
            options=options,
        )

    monkeypatch.setattr(model, "_detect", detect)
    image = np.zeros((8, 14, 3), dtype=np.uint8)
    out = model.detect_tiled(image, tile_size=8, overlap=0.25, score_threshold=0.4, text=["crow"])
    assert seen == [((1, 3, 8, 8), 0.4, ("crow",))] * 2
    assert out.class_names == ("crow",)
    assert out.options["score_threshold"] == 0.4
    assert sorted(out.boxes[:, 0].tolist()) == [0, 6]
    monkeypatch.setattr(model, "variant", SimpleNamespace(outputs=("masks",)))
    with pytest.raises(InputError, match="box detectors only"):
        model.detect_tiled(image)
