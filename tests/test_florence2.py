"""Florence-2 prompt, generation and reusable image checks."""

from __future__ import annotations

import pytest
import torch

import fastforks
from fastforks._core.errors import InputError
from synth import image


def test_card():
    card = fastforks.vision_language.model_card("florence-2-base")
    assert set(card.modes) == {"portable", "kernels"}
    assert set(card.contract().outputs) == {"token_ids", "text", "parsed"}


def test_trigram():
    from fastforks.vision_language.models.florence2.model import _NoRepeatTrigram  # noqa: PLC0415 - torch model

    processor = _NoRepeatTrigram()
    ids = torch.tensor([[3, 4, 0, 3, 4, 5, 3, 4], [3, 4, 5, 2, 0, 1, 1, 1]])
    scores = torch.randn(2, 8)
    expected = scores.clone()
    expected[0, [0, 5]] = -torch.inf
    expected[1, 1] = -torch.inf
    assert torch.equal(processor(ids, scores), expected)
    assert torch.equal(processor(ids[:, :2], scores), scores)


def test_beam_reorder_keeps_the_image():
    """The beams permute their own tokens only: the image's keys and values are the same for all of them."""
    pytest.importorskip("transformers")
    from transformers import BartConfig  # noqa: PLC0415 - optional

    from fastforks.vision_language.models.florence2.decoder import BeamCache  # noqa: PLC0415 - torch model

    cache = BeamCache(BartConfig(decoder_layers=1))
    own, shared = torch.randn(3, 2, 5, 4), torch.randn(1, 2, 7, 4).expand(3, -1, -1, -1)
    cache.self_attention_cache.update(own, own, 0)
    cache.cross_attention_cache.update(shared, shared, 0)
    before = cache.cross_attention_cache.layers[0].keys
    order = torch.tensor([2, 0, 0])
    cache.reorder_cache(order)
    assert torch.equal(cache.self_attention_cache.layers[0].keys, own[order])
    assert cache.cross_attention_cache.layers[0].keys is before


@pytest.mark.slow
@pytest.mark.model
def test_prompts_and_reuse():
    pytest.importorskip("transformers")
    m = fastforks.load("florence-2-base", device="cpu", mode="portable")
    x = image()
    enc = m.encode_image(x)
    assert enc.size == (x.shape[1], x.shape[0])
    result = m(enc)
    assert result.parsed["<CAPTION>"]
    assert result.text
    assert torch.equal(result.token_ids, m(x).token_ids)
    batch = m([x, x], prompt="<OD>", num_beams=1, max_new_tokens=16)
    assert len(batch) == 2
    assert batch[0].parsed == batch[1].parsed
    assert "<OD>" in batch[0].parsed
    for prompt in (
        "",
        "unknown",
        "<OD>car",
        "<OPEN_VOCABULARY_DETECTION>",
        "<REGION_TO_CATEGORY>cat",
        "<REGION_TO_OCR><loc_800><loc_0><loc_20><loc_400>",
    ):
        with pytest.raises(InputError):
            m(enc, prompt=prompt)
    for kwargs in ({"num_beams": False}, {"num_beams": 0}, {"max_new_tokens": 1025}):
        with pytest.raises(InputError):
            m(enc, **kwargs)
    wrong = fastforks.vision_language.EncodedImage(enc.size, enc.features, object())
    with pytest.raises(InputError, match="same model"):
        m(wrong)


@pytest.mark.model
@pytest.mark.gpu
def test_replay_preserves_beams_and_refreshes_the_image():
    """Change source image, beam count and stream between calls."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from fastforks.shared.cuda_graphs import count_replays, graph_request  # noqa: PLC0415

    pytest.importorskip("transformers")
    m = fastforks.load("florence-2-base", device="cuda", mode="kernels")
    inputs = [m.encode_image(image(seed=i)) for i in range(2)]
    stream = torch.cuda.Stream()
    for beams in (3, 1, 3):
        with graph_request(allow_replay=False):
            expected = [m(x, num_beams=beams).token_ids for x in inputs]
        m(inputs[0], num_beams=beams)
        with count_replays() as n:
            held = m(inputs[0], num_beams=beams)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                changed = m(inputs[1], num_beams=beams)
            torch.cuda.current_stream().wait_stream(stream)
        assert n[0] > 0
        assert torch.equal(held.token_ids, expected[0])
        assert torch.equal(changed.token_ids, expected[1])
    prompts = ("<OD>", "<CAPTION>", "<DETAILED_CAPTION>")  # of different lengths: one graph serves them in turn
    with graph_request(allow_replay=False):
        native = [m(inputs[1], prompt=p).token_ids for p in prompts]
    for p, tokens in zip(prompts, native, strict=True):
        with count_replays() as n:
            assert torch.equal(m(inputs[1], prompt=p).token_ids, tokens)
        assert n[0] > 0
    m.release_graphs()
    with count_replays() as n:
        m(inputs[0], num_beams=3)
    assert n[0] == 0
