"""Prompt-cache eviction order and CUDA stream isolation."""

from __future__ import annotations

import pytest
import torch

from fastforks.shared.text_cache import TextCache


def test_repeated_prompts_refresh_recency():
    cache = TextCache[str, str](torch.device("cpu"), 2)
    calls = []

    def encode(prompt: str) -> str:
        calls.append(prompt)
        return prompt.upper()

    prompts = ["a", "b", "a", "c", "a", "b"]
    assert [cache.get(p, encode) for p in prompts] == [p.upper() for p in prompts]
    assert calls == ["a", "b", "c", "b"]


@pytest.mark.gpu
def test_prompt_features_are_local_to_the_producing_cuda_stream():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cache = TextCache[str, torch.Tensor](torch.device("cuda"), 2)
    stream = torch.cuda.Stream()

    def encode(_prompt: str) -> torch.Tensor:
        return torch.ones(3, device="cuda")

    first = cache.get("visual", encode)
    with torch.cuda.stream(stream):
        other = cache.get("visual", encode)
        assert cache.get("visual", encode) is other
    assert cache.get("visual", encode) is first
    assert first.data_ptr() != other.data_ptr()
