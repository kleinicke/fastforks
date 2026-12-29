"""Florence-2 prompt, generation and reusable image checks."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import fastforks
from fastforks._core.errors import InputError
from fastforks._core.preprocess import resize_levels
from fastforks.vision_language.models.florence2.text import MEAN, SIZE, STD
from synth import image


def test_card():
    card = fastforks.vision_language.model_card("florence-2-base")
    assert set(card.modes) == {"portable", "kernels"}
    assert set(card.contract().outputs) == {"token_ids", "text", "parsed"}


def _bart(seed: int, **options: Any) -> Any:
    from transformers import BartConfig, BartForConditionalGeneration  # noqa: PLC0415 - optional

    torch.manual_seed(seed)
    sizes = {f"{side}_{k}": v for side in ("encoder", "decoder") for k, v in (("layers", 2), ("ffn_dim", 32))}
    heads = {"encoder_attention_heads": 2, "decoder_attention_heads": 2}
    config = BartConfig(vocab_size=24, d_model=16, max_position_embeddings=40, init_std=0.5, **sizes, **heads)
    net = BartForConditionalGeneration(config).eval()
    settings = {"early_stopping": True, "no_repeat_ngram_size": 3, "forced_bos_token_id": 0, "forced_eos_token_id": 2}
    for name, value in (settings | options).items():
        setattr(net.generation_config, name, value)
    return net


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("beams", [1, 3])
@pytest.mark.parametrize("kernels", [False, True])
def test_beam_search_is_transformers(kernels, beams, device, monkeypatch):
    """The same texts as `generate`, whatever ends them, across the levels of the history; from graphs on CUDA."""
    pytest.importorskip("transformers")
    from transformers.modeling_outputs import BaseModelOutput  # noqa: PLC0415 - optional

    from fastforks.vision_language.models.florence2 import decoder  # noqa: PLC0415 - torch model
    from fastforks.vision_language.models.florence2.encoder import Encoder, plain  # noqa: PLC0415 - torch model
    from fastforks.vision_language.models.florence2.fused import fused  # noqa: PLC0415 - torch model

    linear = fused if kernels else plain
    monkeypatch.setattr(decoder, "_LEVELS", (8, 16))
    lengths = set()
    for seed in range(5):
        net = _bart(seed).to(device)
        words = torch.randint(3, 24, (1, 7)).to(device)
        with torch.inference_mode():
            want = net.model.encoder(words).last_hidden_state
            encoded = Encoder(net.model.encoder, linear)(net.model.encoder.embed_tokens(words))
            torch.testing.assert_close(encoded, want)
            ours = decoder.Decoder(net.model, net.generation_config, linear, graphs=device == "cuda")
            for limit in (39, 1, 2, 12, 39):  # the graphs are captured after a full history
                options = {"num_beams": beams, "max_new_tokens": limit, "do_sample": False}
                if beams == 1:
                    options["early_stopping"] = False
                theirs = net.generate(encoder_outputs=BaseModelOutput(last_hidden_state=want), **options)[0]
                got = ours(encoded, beams, limit)
                assert got.tolist() == theirs.tolist(), (seed, limit)
                lengths.add(len(got))
    assert min(lengths) == 2
    assert len(lengths) > 3  # some end by themselves
    assert max(lengths) > 17


TASKS = {
    "<OCR>": "", "<OCR_WITH_REGION>": "", "<CAPTION>": "", "<DETAILED_CAPTION>": "", "<MORE_DETAILED_CAPTION>": "",
    "<OD>": "", "<DENSE_REGION_CAPTION>": "", "<REGION_PROPOSAL>": "",
    "<CAPTION_TO_PHRASE_GROUNDING>": "a caf\u00e9, 2 dogs", "<REFERRING_EXPRESSION_SEGMENTATION>": "the <mask> dog",
    "<OPEN_VOCABULARY_DETECTION>": "red car</s>", "<REGION_TO_SEGMENTATION>": "<loc_1><loc_2><loc_30><loc_999>",
    "<REGION_TO_CATEGORY>": "<loc_1><loc_2><loc_3><loc_4>", "<REGION_TO_DESCRIPTION>": "<loc_0><loc_0><loc_9><loc_9>",
    "<REGION_TO_OCR>": "<loc_1><loc_2><loc_3><loc_4>",
}  # fmt: skip


def _answers(count: int) -> list[str]:
    """Texts of words, locations and marks in any order, most of them as the network writes them."""
    rng = random.Random(0)  # noqa: S311 - test inputs
    words = (
        "a dog",
        " the",
        "caf\u00e9 ",
        "it",
        "\n",
        "image",
        "2 cats",
        "<pad>",
        "</s>",
        "<od>",
        "<sep>",
        "<poly>",
        "</poly>",
    )
    out = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randrange(1, 9)):
            parts.append(rng.choice(words))
            parts += (f"<loc_{rng.randrange(1000)}>" for _ in range(rng.choice((0, 1, 4, 5, 8, 8, 9, 12))))
        out.append("</s><s>" + "".join(parts) + "</s>")
    return out


@pytest.mark.slow
@pytest.mark.model
def test_prompts_and_answers_are_transformers(tmp_path):
    transformers = pytest.importorskip("transformers")
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks.vision_language.models.florence2.text import IMAGE_TOKENS, Prompts  # noqa: PLC0415

    card, variant = registry.resolve_any("florence-2-base")
    paths = registry.weights(card, variant)
    for spec, path in zip(variant.weights, paths, strict=True):
        (tmp_path / spec.name.removeprefix("florence-2-base.")).symlink_to(path.resolve())
    theirs = transformers.AutoProcessor.from_pretrained(tmp_path, local_files_only=True)
    ours = Prompts(SimpleNamespace(variant=variant, weights=lambda: paths))
    levels = image()
    pixels = theirs(images=levels, text="<OD>", return_tensors="pt").pixel_values
    x = resize_levels(torch.as_tensor(levels).permute(2, 0, 1)[None], (SIZE, SIZE), cubic=True)
    mean, std = (torch.tensor(v).view(3, 1, 1) * 255 for v in (MEAN, STD))
    torch.testing.assert_close((x - mean) / std, pixels, rtol=0, atol=1e-5)
    for task, argument in TASKS.items():
        want = theirs(text=task + argument, images=levels).input_ids
        got = ours.encode(task + argument, 1024)
        assert (got[0], [51289] * IMAGE_TOKENS + got[1]) == (task, list(want[0] if isinstance(want[0], list) else want))
        for text in _answers(300):
            want = theirs.post_process_generation(text, task=task, image_size=(641, 487))
            assert ours.parse(text, task, (641, 487)) == want, text
    ids = torch.randint(0, 51290, (200,)).tolist()
    assert ours.decode(ids) == theirs.tokenizer.decode(ids, skip_special_tokens=False)


@pytest.mark.slow
@pytest.mark.model
def test_prompts_and_reuse():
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
