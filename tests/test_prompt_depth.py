"""Depth prompts: the `prompt_depth` argument (checks run on the weights if available), network size."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from fastforks import InputError, WeightsError, depth
from fastforks._core import registry
from fastforks.depth.models.prompt_depth_anything.model import network_size
from synth import image, prompt_depth, sparse_prompt

REF = "prompt-depth-anything-s"


def test_network_size() -> None:
    assert network_size(1440, 1920, 1008) == (756, 1008)  # upstream example image
    assert network_size(100, 140, 1008) == (98, 140)  # never upscaled, rounded down to 14
    assert network_size(10, 10, 1008) == (14, 14)


@pytest.fixture(scope="module")
def model() -> depth.DepthModel:
    card, variant = registry.resolve("depth", REF)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {REF} not available locally: {e}")
    return depth.load(REF, device="cpu", max_size=56)


def test_prompt_errors(model: depth.DepthModel) -> None:
    img = image(56, 84)
    p = prompt_depth()
    with pytest.raises(InputError, match="needs a depth prompt"):
        model(img)
    for bad in (
        np.zeros((1, 2, 3, 4)),
        np.full((4, 4), np.nan),
        np.zeros((4, 4)),
        -np.ones((4, 4)),
        np.ones((3, 4, 4)),
    ):
        with pytest.raises(InputError):
            model(img, prompt_depth=bad)
    assert model(img, prompt_depth=p).depth.shape[-2:] == (56, 84)


@pytest.mark.parametrize("ref", ["omni-dc", "any2full-l"])
def test_a_prompt_without_a_measured_value_is_an_error_where_it_sets_the_scale(ref: str) -> None:
    """OMNI-DC and Any2Full take their metres from the prompt alone; one empty map in a batch is named."""
    card, variant = registry.resolve("depth", ref)
    m = object.__new__(depth.DepthModel)
    m._runner = importlib.import_module(f"fastforks.depth.models.{card.family}.model").Portable
    m._device, m.variant = torch.device("cpu"), variant
    p = np.stack([sparse_prompt(), np.full((12, 18), np.nan, np.float32)])
    with pytest.raises(InputError, match="prompt_depth 1 has no measured value"):
        m._prompt(p, 2)
    with pytest.raises(InputError, match="prompt_depth 0 has no measured value"):
        m._prompt_host(np.zeros((12, 18), np.float32), 1)
    assert m._prompt(p[0], 2).shape == (2, 1, 12, 18)


def test_prompt_unused_rejected() -> None:
    card, variant = registry.resolve("depth", "depth-anything-v2-s")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights not available locally: {e}")
    m = depth.load("depth-anything-v2-s", device="cpu")
    with pytest.raises(InputError, match="does not use a depth prompt"):
        m(image(56, 84), prompt_depth=prompt_depth())


def test_sparse_prompt_only_for_completion_models(model: depth.DepthModel) -> None:
    """Holes (0 / NaN) are rejected by Prompt Depth Anything and taken by LingBot-Depth (a hole-only map too)."""
    with pytest.raises(InputError, match="finite and positive"):
        model(image(56, 84), prompt_depth=sparse_prompt())
    card, variant = registry.resolve("depth", "lingbot-depth")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of lingbot-depth not available locally: {e}")
    m = depth.load("lingbot-depth", device="cpu", resolution_level=0)
    for p in (sparse_prompt(), np.zeros((4, 4), np.float32)):
        r = m(image(56, 84), prompt_depth=p)
        assert r.depth.shape[-2:] == (56, 84)
        assert np.isfinite(np.asarray(r.depth)).all()
