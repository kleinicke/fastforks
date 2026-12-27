"""PARSeq: the card, the input resize, early stopping vs the fixed-length (export) decoding, batches of crops."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from fastforks import ocr
from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks.ocr.models.parseq.model import to_input
from fastforks.ocr.models.parseq.net import IMAGE, PARSeq

if TYPE_CHECKING:
    from collections.abc import Sequence


def test_card() -> None:
    cards = {v.id: c for c, v in registry.cards("ocr").values() if c.family == "parseq"}
    assert sorted(cards) == ["parseq", "parseq-tiny"]
    assert cards["parseq"].licence.code == "Apache-2.0"


def test_to_input_range_and_float_images() -> None:
    img = torch.randint(0, 256, (1, 3, 40, 90), dtype=torch.uint8)
    x = to_input(img)
    assert x.shape == (1, 3, *IMAGE)
    assert float(x.min()) >= -1
    assert float(x.max()) <= 1
    torch.testing.assert_close(to_input(img.float() / 255), x, rtol=0, atol=0)  # float input: the same 8-bit levels


@pytest.mark.slow
def test_stop_early_is_the_full_decoding() -> None:
    """`stop=False` (all 26 steps, export) gives the same refined logits as the early exit."""
    torch.manual_seed(0)
    net = PARSeq(192, 3, 6).eval()
    with torch.no_grad():
        net.pos_queries.normal_(0, 0.02)
        net.head.bias[0] = 4  # the end token wins early, so the early exit triggers
        x = torch.rand(2, 3, *IMAGE) * 2 - 1
        a, b = net(x), net(x, stop=False)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


def _runner(device: str, *, cuda_graphs: bool) -> tuple[object, torch.Tensor]:
    from fastforks.ocr.models.parseq.model import Params, Portable  # noqa: PLC0415

    torch.manual_seed(0)
    ref = PARSeq(192, 3, 6)
    with torch.no_grad():
        ref.pos_queries.normal_(0, 0.02)
    ctx = SimpleNamespace(
        params=Params(dim=192, enc_heads=3, dec_heads=6, cuda_graphs=cuda_graphs),
        torch_dtype=torch.float32,
        device=torch.device(device),
        state_dict=ref.state_dict,
    )
    return Portable(ctx), torch.randint(0, 256, (1, 3, 40, 90), dtype=torch.uint8, device=device)  # type: ignore[arg-type]


@torch.inference_mode()
def test_a_batch_of_crops_reads_like_single_crops() -> None:
    runner, _ = _runner("cpu", cuda_graphs=False)
    rng = np.random.default_rng(0)
    crops = [torch.from_numpy(rng.integers(0, 256, (1, 3, h, w), np.uint8)) for h, w in ((40, 90), (17, 200), (64, 20))]
    for got, crop in zip(runner.read_batch(crops), crops, strict=True):
        want = runner(crop)
        assert got["texts"] == want["texts"]
        torch.testing.assert_close(got["scores"], want["scores"], rtol=0, atol=1e-5)
        h, w = crop.shape[2:]
        assert got["boxes"].tolist() == [[[0, 0], [w, 0], [w, h], [0, h]]]


class _Reader:
    """A runner that records the crops per call and reads each one's height."""

    uint8_input = True

    def __init__(self, images: int) -> None:
        self.images, self.calls = images, []

    def read_batch(self, images: Sequence[torch.Tensor]) -> list[dict[str, Any]]:
        self.calls.append(len(images))
        return [{"boxes": torch.zeros(1, 4, 2), "texts": [str(i.shape[-2])], "scores": torch.ones(1)} for i in images]


@pytest.mark.parametrize(("images", "calls"), [(1, [1] * 7), (3, [3, 3, 1])])
def test_lists_and_batches_are_read_in_chunks(images: int, calls: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    model = object.__new__(ocr.OCRModel)
    model._runner = reader = _Reader(images)
    model.device, model.variant, model.backend, model.options = "cpu", SimpleNamespace(ref="x"), None, {}
    monkeypatch.setattr(ocr.OCRModel, "_check_size", lambda _self, _x: None)
    monkeypatch.setattr(ocr.OCRModel, "_session", lambda _self: contextlib.nullcontext())
    monkeypatch.setattr(ocr.OCRModel, "_check_outputs", lambda _self, out, _shapes: out)
    pages = [np.zeros((h, 9, 3), np.uint8) for h in range(10, 17)]
    results: Any = model(pages)
    assert [r.texts for r in results] == [[str(h)] for h in range(10, 17)]
    assert reader.calls == calls
    assert model(pages[0]).texts == ["10"]
    reader.calls.clear()
    results = model(np.zeros((7, 5, 9, 3), np.uint8))
    assert [r.texts for r in list(results)] == [["5"]] * 7
    assert reader.calls == calls
    nested: Any = model([pages[0], np.zeros((2, 5, 9, 3), np.uint8)])
    assert [len(r) if isinstance(r, list) else r.texts for r in nested] == [["10"], 2]
    with pytest.raises(InputError, match="empty list"):
        model([])
    model.device = "mlx"  # an array runner gets NumPy images
    monkeypatch.setattr(ocr.OCRModel, "_load", lambda _self, image: np.asarray(image).transpose(0, 3, 1, 2))
    results = model(np.zeros((7, 5, 9, 3), np.uint8))
    assert isinstance(results, list)
    assert [r.texts for r in results] == [["5"]] * 7


def test_no_graph_on_cpu() -> None:
    runner, _ = _runner("cpu", cuda_graphs=True)
    assert runner._graphs is None
    runner.release_graphs()


@pytest.mark.gpu
@torch.inference_mode()
@pytest.mark.usefixtures("graph_lifecycle")
def test_graph_replay_matches_eager() -> None:
    """The CUDA graph replays the AR loop, then the eager-length refinement matches the early-exit result."""
    graphed, img = _runner("cuda", cuda_graphs=True)
    eager, _ = _runner("cuda", cuda_graphs=False)
    ref = eager(img)
    for _ in range(4):  # call 1 eager, call 2 captures, the rest replay
        out = graphed(img)
        assert out["texts"] == ref["texts"]
        torch.testing.assert_close(out["scores"], ref["scores"], rtol=0, atol=0)
    assert len(graphed._graphs.graphs) == 1
    x = to_input(img)
    torch.testing.assert_close(graphed._logits(x), eager.net(x), rtol=0, atol=0)
    graphed.release_graphs()
    assert not graphed._graphs.graphs
