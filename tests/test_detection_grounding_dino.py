"""Grounding DINO: caption building, phrase masks, the processor's input path and the BERT tokenizer vs transformers."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks._core.patch import override
from fastforks.detection.models.grounding_dino.model import (
    MEAN,
    SEPARATORS,
    STD,
    Kernels,
    Portable,
    Text,
    _attention_forward,
    _msda,
    phrase_masks,
    split_names,
    target_size,
)
from fastforks.shared.bert_tokenizer import BertTokenizer, basic
from fastforks.shared.text_cache import TextCache

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", ".", "?", "cat", "dog", "hot", "##dog", "remote", "control"]


@pytest.mark.slow
@pytest.mark.parametrize("coordinates", [2, 4])
@pytest.mark.parametrize("family", ["GroundingDino", "MMGroundingDino"])
def test_export_attention_matches_upstream(coordinates: int, family: str) -> None:
    """The ONNX tracing path preserves attention for point and box reference coordinates."""
    tf = pytest.importorskip("transformers")
    torch.manual_seed(11)
    module_name = "grounding_dino" if family == "GroundingDino" else "mm_grounding_dino"
    module = importlib.import_module(f"transformers.models.{module_name}.modeling_{module_name}")
    config = getattr(tf, f"{family}Config")(d_model=32, num_feature_levels=2)
    att = getattr(module, f"{family}MultiscaleDeformableAttention")(config, num_heads=4, n_points=2).eval()
    att.attn.forward = _msda
    shapes = torch.tensor([[2, 2], [1, 1]])
    inputs = (
        torch.randn(1, 3, 32),
        torch.ones(1, 5, dtype=torch.bool),
        torch.randn(1, 5, 32),
        None,
        None,
        torch.rand(1, 3, 2, coordinates),
        shapes,
        [(2, 2), (1, 1)],
        torch.tensor([0, 4]),
        False,
    )
    with torch.inference_mode():
        expected = att(*inputs)
        override(att, _attention_forward)
        eager = att(*inputs)
        compiled = torch.compile(att, backend="eager")(*inputs)
        exported = torch.export.export(att, inputs, strict=False).module()(*inputs)
    for got in (eager, compiled, exported):
        for a, b in zip(got, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def _runner(tmp_path, max_len: int = 256) -> Portable:
    (tmp_path / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    runner = object.__new__(Portable)
    runner.tokenizer = BertTokenizer(tmp_path / "vocab.txt")
    runner.separators = {runner.tokenizer.vocab[s] for s in SEPARATORS}
    runner.max_len = max_len
    runner.mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    runner.std = torch.tensor(STD).view(1, 3, 1, 1)
    return runner


def test_caption_tokens_and_class_maps(tmp_path) -> None:
    r = _runner(tmp_path)
    ids, classes = r.caption(("Cat", "hotdog", "remote control"))
    assert ids == [2, 6, 4, 8, 9, 4, 10, 11, 4, 3]  # [CLS] cat . hot ##dog . remote control . [SEP]
    want = torch.zeros(3, 10)
    want[0, 1], want[1, 3:5], want[2, 6:8] = 1, 0.5, 0.5
    torch.testing.assert_close(classes, want)
    att, pos = phrase_masks(ids, r.separators)
    assert pos.tolist() == [0, 0, 0, 0, 1, 0, 0, 1, 0, 0]
    assert att[3].tolist() == [i in (3, 4, 5) for i in range(10)]  # "hot" sees its phrase and the closing "."
    assert att[0].tolist() == [i == 0 for i in range(10)]  # [CLS] only itself
    with pytest.raises(InputError, match="tokens"):
        _runner(tmp_path, max_len=9).caption(("Cat", "hotdog", "remote control"))
    with pytest.raises(InputError, match="no tokens"):
        r.caption(("cat", "."))


def test_long_lists_run_as_several_captions(tmp_path, monkeypatch) -> None:
    """One call with a list over the token limit = the calls with its parts, labels shifted, best scores first."""
    names = ("cat", "hotdog", "remote control", "dog")
    r = _runner(tmp_path, max_len=9)
    assert split_names(r.tokenizer, names, 9) == [("cat", "hotdog"), ("remote control", "dog")]
    assert split_names(r.tokenizer, names, 256) == [names]
    r.default, r.graphs, r._text = names, None, TextCache(torch.device("cpu"), 8)
    r.ctx = SimpleNamespace(params=SimpleNamespace(max_detections=5))

    def encode(part: tuple[str, ...]) -> Text:
        ids, classes = r.caption(part)
        ids = torch.tensor([ids])
        return Text(ids, ids > 0, ids, ids, classes)

    def condition(_vision: object, ids: torch.Tensor, *_: object) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(int(ids.sum()))
        return torch.randn(1, 6, ids.shape[1], generator=g), torch.rand(1, 6, 4, generator=g)

    for name, fn in (("_encode_text", encode), ("_condition", condition), ("_visual_features", lambda x: x)):
        monkeypatch.setattr(r, name, fn, raising=False)
    monkeypatch.setattr(r, "_image", lambda x, t: condition(x, t.features))
    image = torch.rand(1, 3, 40, 50)
    out = r(image, 0.3)
    parts = [r(image, 0.3, text=names[:2]), r(image, 0.3, text=names[2:])]
    rows = [
        (s, b, n + 2 * i)
        for i, p in enumerate(parts)
        for s, b, n in zip(p["scores"].tolist(), p["boxes"].tolist(), p["labels"].tolist(), strict=True)
    ]
    rows.sort(key=lambda row: -row[0])
    assert len(rows) > 5
    assert (out["scores"].tolist(), out["boxes"].tolist(), out["labels"].tolist()) == tuple(
        map(list, zip(*rows[:5], strict=True))
    )
    grouped = r.detect_queries(image, 0.3, [names, names[:2]])
    assert all(torch.equal(grouped[0][k], out[k]) and torch.equal(grouped[1][k], parts[0][k]) for k in out)


def test_target_size_is_the_processors() -> None:
    assert target_size(480, 640) == (800, 1066)
    assert target_size(640, 480) == (1066, 800)
    assert target_size(800, 1344) == (793, 1333)
    assert target_size(800, 800) == (800, 800)


def test_basic_tokenizer_splits_punctuation_accents_and_cjk() -> None:
    assert basic("Ölgemälde,  hot-dog\t猫x") == ["olgemalde", ",", "hot", "-", "dog", "猫", "x"]


@pytest.mark.slow  # imports transformers
@pytest.mark.parametrize("hw", [(150, 130), (900, 1700), (800, 640)])  # upscale, downscale (long side), short side
def test_pixels_match_the_transformers_processor(tmp_path, hw: tuple[int, int]) -> None:
    transformers = pytest.importorskip("transformers")
    img = np.random.default_rng(0).integers(0, 256, (*hw, 3), dtype=np.uint8)
    want = transformers.GroundingDinoImageProcessor()(images=img, return_tensors="pt")["pixel_values"]
    got = _runner(tmp_path).pixels(torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)  # CPU: the same uint8 resize kernel


@pytest.mark.slow  # imports transformers
def test_phrase_masks_match_transformers() -> None:
    pytest.importorskip("transformers")
    from transformers.models.grounding_dino import modeling_grounding_dino as m  # noqa: PLC0415

    ids = [101, 2711, 1012, 3902, 2482, 1012, 2482, 1029, 102]
    att, pos = phrase_masks(ids, {101, 102, 1012, 1029})
    want_att, want_pos = m.generate_masks_with_special_tokens_and_transfer_map(torch.tensor([ids]))
    assert np.array_equal(att, want_att[0].numpy())
    assert np.array_equal(pos, want_pos[0].numpy())


@pytest.mark.slow
@pytest.mark.model
def test_bert_tokenizer_matches_transformers() -> None:
    transformers = pytest.importorskip("transformers")
    card, variant = registry.resolve("detection", "grounding-dino-tiny")
    vocab = registry.weights(card, variant, allow_download=False)[2]
    ours = BertTokenizer(vocab)
    theirs = transformers.BertTokenizer(str(vocab))
    texts = ["dining table . teddy bear .", "a photo of a  Hot-Dog!", "ein Ölgemälde 猫", "x" * 120, "naïve café's"]
    for text in texts:
        assert ours(text) == theirs(text)["input_ids"], text


def test_kernels_positions_are_upstreams() -> None:
    """The encodings from one row and one column equal those of the whole maps, bit for bit."""
    pytest.importorskip("transformers")
    from transformers import GroundingDinoConfig  # noqa: PLC0415 - optional
    from transformers.models.grounding_dino.modeling_grounding_dino import (  # noqa: PLC0415 - optional
        GroundingDinoSinePositionEmbedding,
    )

    config = GroundingDinoConfig(d_model=32)
    encode, levels, shapes = GroundingDinoSinePositionEmbedding(config), torch.randn(2, 32), [(5, 7), (2, 3)]
    model = SimpleNamespace(backbone=SimpleNamespace(position_embedding=encode), level_embed=levels)
    runner = SimpleNamespace(net=SimpleNamespace(model=model, config=config), dt=torch.float32)
    want = [
        encode(torch.zeros(1), torch.ones((1, *shape), dtype=torch.bool))[0].flatten(1).T + level
        for shape, level in zip(shapes, levels, strict=True)
    ]
    assert torch.equal(Kernels._positions(runner, shapes, torch.zeros(1)), torch.cat(want))
