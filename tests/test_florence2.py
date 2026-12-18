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
    assert card.kernel_libs == ("torch_ln",)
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
