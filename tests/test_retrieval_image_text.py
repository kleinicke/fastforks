"""CLIP / SigLIP 2 text towers: the cards, the token layout and the `encode_text` / `zero_shot` / `search` API."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fastforks
from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks.retrieval import RetrievalModel, RetrievalResult, pairs, top_k
from fastforks.retrieval._runner import Runner
from fastforks.retrieval.models.image_text.common import crop_start
from fastforks.retrieval.models.image_text.model import Portable
from fastforks.retrieval.models.image_text.openclip import _projection_layout, convert
from fastforks.shared.text_cache import TextCache

REFS = [
    "bioclip-text",
    "bioclip-2-text",
    "clip-b32-openai-text",
    "clip-b16-openai-text",
    "clip-l14-openai-text",
    "siglip2-b16-256-text",
    "siglip2-l16-256-text",
]


@pytest.mark.parametrize("ref", REFS)
def test_card(ref: str) -> None:
    card, variant = registry.cards("retrieval")[ref]
    p = {**card.params, **variant.params}
    assert Portable.Params(**p).open_clip == ref.startswith("bioclip")
    assert variant.outputs == ("descriptor",)
    assert (p["kind"] == "siglip") == ref.startswith("siglip2")
    assert p["context"] == (64 if p["kind"] == "siglip" else 77)
    licence = (
        {**card.licence.__dict__, **variant.licence} if hasattr(card.licence, "__dict__") else dict(variant.licence)
    )
    assert card.licence.code == "Apache-2.0"
    assert licence.get("weights", card.licence.weights) in {"MIT", "Apache-2.0"}  # commercial use is allowed
    assert licence.get("evidence", card.licence.evidence)
    for w in variant.weights:
        assert len(w.sha256) == 64
        assert w.size > 0
        assert w.url.startswith("https://huggingface.co/")
        assert "/resolve/" in w.url


def _bare(kind: str, context: int) -> Portable:
    """A `Portable` without a network: only the tokenizer fields `tokens` reads."""
    r = object.__new__(Portable)
    r.ctx = SimpleNamespace(params=SimpleNamespace(context=context, dim=1), device="cpu")
    r.sigmoid = kind == "siglip"  # ty: ignore[invalid-attribute-access]
    r._encode = lambda s: [5] * len(s.split()) + ([1] if kind == "siglip" else [])
    return r


def test_siglip_tokens_pad_and_keep_end_token() -> None:
    r = _bare("siglip", 4)
    assert r.tokens(["a b"]).tolist() == [[5, 5, 1, 0]]
    assert r.tokens(["a b c d e f"]).tolist() == [[5, 5, 5, 1]]  # truncated: the end token stays last


def test_clip_tokens_pad_to_longest() -> None:
    assert _bare("clip", 5).tokens(["a b", "a"]).tolist() == [[5, 5], [5, 0]]  # to the longest text, not the context


class _Text(Runner):
    """Two fixed label embeddings; the 'image' is its own descriptor."""

    text = True
    scale = 10.0

    def __init__(self, *, sigmoid: bool) -> None:
        self.sigmoid = sigmoid  # ty: ignore[invalid-attribute-access]
        self.bias = -1.0 if sigmoid else 0.0

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"descriptor": image}

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        eye = torch.eye(3)
        return torch.stack([eye[len(t) % 3] for t in texts])


def _model(runner: Runner) -> RetrievalModel:
    class Stub(RetrievalModel):
        dim = 3  # type: ignore[assignment]

        def __init__(self) -> None:
            self._runner = runner
            self.variant = SimpleNamespace(ref="stub@1")
            self.card = SimpleNamespace(task="retrieval")

        def _session(self, **_: object):
            return contextlib.nullcontext()

        def _check_outputs(self, out, shapes, **_):
            assert {k: tuple(v.shape) for k, v in out.items()} == shapes
            return out

        def __call__(self, image):
            return RetrievalResult(image.reshape(-1, 3), "stub@1", "portable")

    return Stub()


def test_encode_text_shapes_and_errors() -> None:
    m = _model(_Text(sigmoid=False))
    assert m.encode_text("a").shape == (3,)
    assert m.encode_text(["a", "bb"]).shape == (2, 3)
    for bad in ([], [1], 5):
        with pytest.raises(InputError, match="texts must be"):
            m.encode_text(bad)  # type: ignore[arg-type]
    plain = _model(_Text(sigmoid=False))
    plain._runner.text = False  # type: ignore[misc]  # ty: ignore[invalid-attribute-access]
    with pytest.raises(InputError, match="no text tower"):
        plain.encode_text("a")


def test_zero_shot_softmax_and_sigmoid() -> None:
    img = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).reshape(2, 3, 1, 1)
    labels = ["a", "bb", "ccc"]  # embeddings e1, e2, e0 (length % 3)
    p = _model(_Text(sigmoid=False)).zero_shot(img, labels, template="{}")
    assert p.shape == (2, 3)
    assert torch.allclose(p.sum(-1), torch.ones(2))
    assert p.argmax(-1).tolist() == [2, 0]
    s = _model(_Text(sigmoid=True)).zero_shot(img[0], labels, template="{}")
    assert s.shape == (3,)
    assert torch.allclose(s[2], torch.sigmoid(torch.tensor(9.0)))
    assert torch.allclose(s[0], torch.sigmoid(torch.tensor(-1.0)))


def test_search_orders_images() -> None:
    m = _model(_Text(sigmoid=False))
    db = torch.eye(3)
    scores, index = m.search("a", db, k=2)  # "a" -> e1
    assert index[0] == 1
    assert scores.shape == index.shape == (2,)
    assert m.search(["a", "bb"], db, k=1)[1].shape == (2, 1)


def test_zero_shot_rejects_a_bare_label_string_and_a_template_without_slot() -> None:
    m = _model(_Text(sigmoid=False))
    img = torch.tensor([1.0, 0.0, 0.0]).reshape(1, 3, 1, 1)
    with pytest.raises(InputError, match="labels must be"):
        m.zero_shot(img, "cat")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="labels must be"):
        m.zero_shot(img, [])
    with pytest.raises(InputError, match=r"template must contain"):
        m.zero_shot(img, ["a", "b"], template="a photo")


class _ArrayText(_Text):
    """`_Text` of an array runner: NumPy in and out."""

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override]
        return {"descriptor": image}

    def encode_text(self, texts: list[str]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        return np.eye(3, dtype=np.float32)[[len(t) % 3 for t in texts]]


@pytest.mark.parametrize("sigmoid", [False, True])
def test_numpy_zero_shot_search_pairs_match_torch(*, sigmoid: bool) -> None:
    """NumPy descriptors (an array runner under NumPy outputs) score, rank and pair as the torch tensors do."""
    img = np.random.default_rng(0).random((4, 3, 1, 1), np.float32)
    a, t = _model(_ArrayText(sigmoid=sigmoid)), _model(_Text(sigmoid=sigmoid))
    labels = ["a", "bb", "ccc"]
    p = a.zero_shot(img, labels, template="{}")
    assert isinstance(p, np.ndarray)
    assert p.dtype == np.float32
    np.testing.assert_allclose(p, t.zero_shot(torch.from_numpy(img), labels, template="{}").numpy(), rtol=1e-6)
    fastforks.set_outputs("numpy")
    try:
        q = t.zero_shot(torch.from_numpy(img), labels, template="{}")
    finally:
        fastforks.set_outputs(None)
    assert isinstance(q, np.ndarray)
    np.testing.assert_allclose(q, p, rtol=1e-6)
    db = img.reshape(4, 3)
    for x, y in zip(a.search("a", db, k=3), t.search("a", torch.from_numpy(db), k=3), strict=True):
        assert isinstance(x, np.ndarray)
        np.testing.assert_allclose(x, y.numpy(), rtol=1e-6)
    found = pairs(db, k=2)
    assert isinstance(found, np.ndarray)
    np.testing.assert_array_equal(found, pairs(torch.from_numpy(db), k=2).numpy())
    s, i = top_k(db, torch.from_numpy(db), k=1)  # a tensor on either side: a torch search
    assert isinstance(s, torch.Tensor)
    assert isinstance(i, torch.Tensor)
    with pytest.raises(InputError, match="float tensor"):
        top_k(np.arange(3))
    with pytest.raises(InputError, match="do not match"):
        top_k(db, np.zeros((2, 4), np.float32), k=1)


@pytest.mark.parametrize(("count", "length"), [(2, 3), (1300, 8), (256, 80)])
def test_repeated_texts_are_encoded_once(count, length, monkeypatch: pytest.MonkeyPatch) -> None:
    texts = [f"{i:0{length}}" for i in range(count)]
    runner = _bare("clip", 5)
    runner._text_cache = TextCache(torch.device("cpu"), size=4)
    runner._long_text_cache = TextCache(torch.device("cpu"), size=1)
    seen = []
    monkeypatch.setattr(runner, "tokens", lambda group: seen.extend(group) or group)
    monkeypatch.setattr(runner, "_text_features", lambda group: torch.tensor([[float(s)] for s in group]))
    want = [[float(s)] for s in texts]
    runner.encode_text(texts).zero_()  # the cached embeddings stay private
    assert runner.encode_text(texts).tolist() == want
    assert seen == texts
    assert runner.encode_text(texts[::-1]).tolist() == want[::-1]
    assert seen == texts + texts[::-1]


def test_siglip_words_stay_in_host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The text tower gets the embeddings of the token table, and its output is the whole network's."""
    from fastforks.retrieval.models.image_text import model as image_text  # noqa: PLC0415
    from fastforks.shared.hf_net import read_config  # noqa: PLC0415
    from fastforks.shared.hf_net.clip import Siglip  # noqa: PLC0415

    size = {"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2}
    text = {**size, "vocab_size": 50, "max_position_embeddings": 4, "projection_size": 8}
    config = {"text_config": text, "vision_config": {**size, "image_size": 16, "patch_size": 8}}
    net = Siglip(read_config(config, Siglip.DEFAULTS)).eval().requires_grad_(requires_grad=False)
    ids = torch.tensor([[7, 9, 1, 0], [9, 30, 7, 1]])
    want = torch.nn.functional.normalize(net.text_model(net.text_model.embeddings.token_embedding(ids)), dim=-1)
    monkeypatch.setattr(image_text, "build", lambda *_a, **_k: net)
    monkeypatch.setattr(Portable, "_tokenizer", lambda self: setattr(self, "sigmoid", True))
    monkeypatch.setattr(Portable, "rows", lambda _self, _texts: ids.tolist())
    params = SimpleNamespace(open_clip=False, dim=8, context=4)
    r = Portable(SimpleNamespace(params=params, device=torch.device("cpu"), torch_dtype=torch.float32))  # ty: ignore[invalid-argument-type]
    assert r.net.text_model.embeddings.token_embedding.weight is None
    torch.testing.assert_close(r.encode_text(["a", "b"]), want, rtol=0, atol=1e-6)


def test_openclip_crop() -> None:
    assert [crop_start(n, open_clip=True) for n in range(8)] == [0, 0, 1, 2, 2, 2, 3, 4]
    assert [crop_start(n, open_clip=False) for n in range(8)] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
    ]


def test_openclip_projections_and_qkv() -> None:
    packed = torch.arange(24).reshape(6, 4)
    state = convert(
        {
            "visual.transformer.resblocks.0.attn.in_proj_weight": packed,
            "transformer.resblocks.1.attn.in_proj_bias": packed[:, 0],
            "visual.proj": packed,
            "text_projection": packed[:, :2],
        }
    )
    for index, part in enumerate("qkv"):
        x = packed.chunk(3)[index]
        assert torch.equal(state[f"vision_model.encoder.layers.0.self_attn.{part}_proj.weight"], x)
        assert torch.equal(state[f"text_model.encoder.layers.1.self_attn.{part}_proj.bias"], x[:, 0])
    assert torch.equal(state["visual_projection.weight"], packed.T)
    assert torch.equal(state["text_projection.weight"], packed[:, :2].T)


@pytest.mark.parametrize("assign", [False, True])
def test_openclip_projection_layout_after_load(assign):
    matrix = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    layer = torch.nn.Linear(6, 4, bias=False)
    layer.load_state_dict({"weight": matrix.T}, assign=assign)
    parameter = layer.weight
    _projection_layout(layer)
    assert torch.equal(layer.weight, matrix.T)
    assert layer.weight.stride() == matrix.T.stride()
    if assign:
        assert layer.weight is parameter
        assert layer.weight.data_ptr() == matrix.data_ptr()
