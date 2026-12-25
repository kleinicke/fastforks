"""Constants shared by the SD2 depth and surface normal networks."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from fastforks import WeightsError
from fastforks._core.upload import capture_uploads
from fastforks.shared.sd2 import EMPTY_PROMPT_77, Noise, torch_net
from fastforks.shared.sd2.net.fast import Fast
from fastforks.shared.sd2.net.unet import UNet2DConditionModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import make_sd2_empty_text


def test_replay_keeps_every_seeded_draw_when_a_module_changes_size() -> None:
    noise = Noise(197, draws=3)
    cpu = torch.device("cpu")
    first = noise(torch.Size((1, 4, 8, 8)), cpu, torch.float32)
    with capture_uploads() as held:
        assert noise(torch.Size((1, 4, 8, 8)), cpu, torch.float32) is first
    noise(torch.Size((1, 4, 8, 16)), cpu, torch.float32)
    assert all(x is y for x, y in zip(held, first, strict=True))


def test_noise_keeps_the_outputs_of_the_part_that_reads_only_it() -> None:
    """Computed once per shape; normal tensors, as a module traced after the call holds them."""
    shapes = []

    def part(z: torch.Tensor) -> tuple[torch.Tensor, ...]:
        shapes.append(tuple(z.shape))
        return z + 1, 2 * z

    cpu, noise = torch.device("cpu"), Noise(197, then=part)
    with torch.inference_mode():
        first = noise(torch.Size((1, 4, 8, 8)), cpu, torch.float32)
        assert noise(torch.Size((1, 4, 8, 8)), cpu, torch.float32) is first
        noise(torch.Size((1, 4, 8, 16)), cpu, torch.float32)
    (z,) = Noise(197)(torch.Size((1, 4, 8, 8)), cpu, torch.float32)
    assert shapes == [(1, 4, 8, 8), (1, 4, 8, 16)]
    assert torch.equal(first[0], z + 1)
    assert torch.equal(first[1], 2 * z)
    assert not any(t.is_inference() for t in first)


@pytest.mark.slow
@pytest.mark.parametrize("family", sorted(make_sd2_empty_text.ENCODERS))
def test_shipped_text_states_are_the_text_encoders(family: str) -> None:
    """Bit for bit what the released text encoder gives for the empty prompt (needs the encoder's file)."""
    try:
        want = make_sd2_empty_text.states(family, allow_download=False)
    except WeightsError as e:
        pytest.skip(str(e))
    with np.load(torch_net.EMPTY_TEXT) as f:
        np.testing.assert_array_equal(f[family], want)


def test_a_text_encoder_of_the_user_replaces_the_shipped_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch_net, "encode_text", lambda path, prompt: (path, prompt))
    unet = tmp_path / "unet" / "model.safetensors"
    ctx: Any = SimpleNamespace(user_weights=None, card=SimpleNamespace(family="stablenormal"))
    shipped = torch_net.text_states(ctx, EMPTY_PROMPT_77)
    assert shipped.shape == (1, 77, 1024)
    ctx.user_weights = (unet,)
    torch.testing.assert_close(torch_net.text_states(ctx, EMPTY_PROMPT_77), shipped, rtol=0, atol=0)
    encoder = tmp_path / "text_encoder" / "model.safetensors"
    encoder.parent.mkdir()
    encoder.touch()
    assert torch_net.text_states(ctx, EMPTY_PROMPT_77) == (encoder, EMPTY_PROMPT_77)


@torch.inference_mode()
def test_constant_projections_are_only_released_for_owned_unets(monkeypatch: pytest.MonkeyPatch) -> None:
    def conv(
        _self: Fast,
        x: torch.Tensor,
        c: torch.nn.Conv2d,
        bias: torch.Tensor | None = None,
        res: torch.Tensor | float = 0,
    ) -> torch.Tensor:
        b = c.bias if bias is None else bias
        return torch.nn.functional.conv2d(x, c.weight, b, c.stride, c.padding, c.dilation) + res

    # Exercise the fixed-prompt path on CPU with the same layout and bias inputs.
    monkeypatch.setattr(Fast, "conv", conv)
    net = UNet2DConditionModel(channels=(32, 64), heads=(1, 2), cross=16, class_embed=4).eval()
    text = torch.randn(1, 3, 16)
    labels = torch.ones(1, 4)
    fast = Fast(net, text, [3, 7], labels)
    x = torch.randn(1, 8, 7, 9)  # odd sides also exercise the explicit-size upsample
    before = {t: fast.unet_forward(x, t) for t in (3, 7)}
    assert any("attn2.to_k" in k for k in net.state_dict())
    fast.release_constant_projections()
    assert not any(
        name in k
        for name in ("time_embedding", "class_embedding", "time_emb_proj", "attn2.to_k", "attn2.to_v")
        for k in net.state_dict()
    )
    for t, expected in before.items():
        assert torch.equal(fast.unet_forward(x, t), expected)
