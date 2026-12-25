"""Lists of images of different sizes in one network call of the detectors with a fixed input size."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks import Backend, InputError
from fastforks.detection import DetectionModel, DetectionResult, load
from fastforks.detection._runner import KERNELS_LIST, joined, list_graphs, sizes
from fastforks.shared.cuda_graphs import GraphCache
from synth import image

FIXED = ["yolox-tiny", "rtmdet-tiny-coco", "dfine-n-coco", "rtdetrv2-s-coco", "lw-detr-tiny-coco", "rf-detr-n-coco"]


def _model(monkeypatch: pytest.MonkeyPatch, calls: list[int], mode: str = "portable") -> DetectionModel:
    """A detector that finds one box, the whole image, and notes how many images each network call has.

    `mode`: that of its backend on CUDA (the tensors are on the CPU), "cpu", or "single": a runner without lists.
    """

    def detect_batch(images, threshold):
        calls.append(len(images))
        joined(images, lambda x: torch.nn.functional.interpolate(x.float(), (8, 8)))
        return [
            {
                "boxes": torch.tensor([[0.0, 0.0, w, h]]),
                "scores": torch.tensor([threshold]),
                "labels": torch.tensor([0]),
            }
            for h, w in sizes(images)
        ]

    model = object.__new__(DetectionModel)
    lists, device = mode != "single", "cpu" if mode == "cpu" else "cuda:0"
    runner = SimpleNamespace(open_vocabulary=False, uint8_input=True, lists=lists, batch=None, batch_pixels=None)
    runner.ctx = SimpleNamespace(params=SimpleNamespace(size=8))
    runner.detect_batch = detect_batch
    variant = SimpleNamespace(ref="test@1", outputs=("boxes", "labels", "scores"))
    values = {
        "_runner": type("R", (SimpleNamespace,), {"__call__": lambda self, x, t: self.detect_batch(x, t)[0]})(
            **vars(runner)
        ),
        "variant": variant,
        "card": SimpleNamespace(task="detection", option_min={}, option_max={}),
        "backend": Backend("kernels" if mode == "kernels" else "portable", device, "float32"),
        "class_names": ("thing",),
        "options": {},
        "_min_size": 4,
        "_fits": None,
        "_nan_check": lambda _values: None,
        "_session": contextlib.nullcontext,
    }
    for name, value in values.items():
        monkeypatch.setattr(model, name, value, raising=False)
    model.device = torch.device("cpu")
    return model


def _images(n: int) -> list[np.ndarray]:
    return [np.zeros((10 + i, 40 - i, 3), dtype=np.uint8) for i in range(n)]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("single", [1] * 19), ("cpu", [1] * 19), ("portable", [8, 8, 3]), ("kernels", [4, 4, 4, 4, 1, 1, 1])],
)
def test_a_list_runs_in_few_network_calls(monkeypatch: pytest.MonkeyPatch, mode: str, expected: list[int]) -> None:
    calls: list[int] = []
    model = _model(monkeypatch, calls, mode)
    images = _images(19)
    out = model(images, score_threshold=0.25)
    assert calls == expected
    assert [r.boxes[0].tolist() for r in out] == [[0, 0, x.shape[1], x.shape[0]] for x in images]
    assert all(r.options["score_threshold"] == 0.25 for r in out)
    tiles = model.detect_tiled(
        np.zeros((8, 40, 3), dtype=np.uint8), overlap=0.0, iou_threshold=1.0, score_threshold=0.5
    )
    assert sorted(tiles.boxes[:, 0].tolist()) == [0, 8, 16, 24, 32]


def test_lists_fall_back_and_raise_as_single_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    model = _model(monkeypatch, calls)
    batch = np.zeros((2, 10, 10, 3), dtype=np.uint8)
    assert [len(r) for r in model([batch, batch])] == [2, 2]  # a list of batches: one call per batch
    assert calls == [2, 2]
    with pytest.raises(InputError, match="at least 4 px"):
        model([*_images(2), np.zeros((3, 9, 3), dtype=np.uint8)])
    with pytest.raises(InputError, match="fixed label set"):
        model(_images(2), text=["cat"])


def test_only_a_large_batch_counts_as_a_larger_input() -> None:
    cache = list_graphs(GraphCache)(torch.relu)
    cache.graphs["one"] = (None, (torch.empty(1, 3, 8, 8),), None)  # ty: ignore[invalid-assignment] - no graph needed
    assert not cache._much_larger(torch.empty(KERNELS_LIST, 3, 8, 8))
    assert cache._much_larger(torch.empty(2 * KERNELS_LIST, 3, 8, 8))


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_lists_and_single_images_in_turn_both_get_a_graph() -> None:
    cache = list_graphs(GraphCache)(lambda x: x * 2, capture_after=3)
    for _ in range(5):
        for n in (KERNELS_LIST, 1):
            x = torch.ones(n, 3, 8, 8, device="cuda")
            out = cache.run(n, x)
            assert out is None or torch.equal(out, x * 2)
    assert set(cache.graphs) == {KERNELS_LIST, 1}
    cache.release()


@pytest.mark.model
@pytest.mark.slow
@pytest.mark.parametrize("ref", [*FIXED, "rf-detr-seg-n-coco"])
@pytest.mark.parametrize("mode", ["portable", pytest.param("kernels", marks=pytest.mark.gpu)])
@torch.inference_mode()
def test_a_list_gives_the_results_of_single_calls(ref: str, mode: str) -> None:
    model = load(ref, device="cuda" if mode == "kernels" else "cpu", mode=mode, score_threshold=0.0)
    images = [image(*hw, seed=i) for i, hw in enumerate([(240, 320), (333, 201), (120, 400), (300, 300)])]

    def many(xs: list[np.ndarray]) -> list[DetectionResult]:
        return model._detect_list([model._image(x) for x in xs], 0.0, {})  # `model(xs)` on the CPU: one by one

    for i, (got, x) in enumerate(zip(many(images), images, strict=True)):
        want = model(x)
        assert len(got) == len(want)
        n = min(20, len(want))  # equal scores can swap their order further down
        torch.testing.assert_close(got.scores[:n], want.scores[:n], rtol=0, atol=2e-2 if mode == "kernels" else 1e-3)
        if mode == "kernels":
            # float16 rounds a batch differently, which moves the boxes of these images without objects: compare with a
            # batch of the same image
            want = many([x] * len(images))[i]
        near = (got.scores[:n, None] - want.scores[None, :n]).abs() <= 1e-3
        apart = (got.boxes[:n, None] - want.boxes[None, :n]).abs().amax(-1) / max(x.shape[:2])
        same = near & (got.labels[:n, None] == want.labels[None, :n]) & (apart <= 1e-3)
        assert same.any(1).float().mean() >= 0.9
        if want.masks is not None:
            assert (got.masks[0] != want.masks[0]).float().mean() < 0.02
