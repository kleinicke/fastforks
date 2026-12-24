"""Constants shared by the SD2 depth and surface normal networks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.upload import capture_uploads
from fastforks.shared.sd2 import Noise
from fastforks.shared.sd2.net.fast import Fast
from fastforks.shared.sd2.net.unet import UNet2DConditionModel

if TYPE_CHECKING:
    import pytest


def test_replay_keeps_every_seeded_draw_when_a_module_changes_size() -> None:
    noise = Noise(197, draws=3)
    cpu = torch.device("cpu")
    first = noise(torch.Size((1, 4, 8, 8)), cpu, torch.float32)
    with capture_uploads() as held:
        assert noise(torch.Size((1, 4, 8, 8)), cpu, torch.float32) is first
    noise(torch.Size((1, 4, 8, 16)), cpu, torch.float32)
    assert all(x is y for x, y in zip(held, first, strict=True))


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
