"""SPAN: the card's variants, the once-fused network against upstream's per-call fusion, export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import restoration
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks.restoration.models.span.net import SPAN

if TYPE_CHECKING:
    from pathlib import Path

VARIANTS = {"span-x4": 4, "span-x2": 2}


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("restoration").values() if c.family == "span"}
    assert sorted(cards) == sorted(VARIANTS)
    for vid, scale in VARIANTS.items():
        card, variant = cards[vid]
        assert {**card.params, **variant.params}["scale"] == scale, vid


@pytest.mark.parametrize("ref", sorted(VARIANTS))
def test_fused_once_matches_upstream_eval(tmp_path: Path, ref: str) -> None:
    torch.manual_seed(0)
    net = SPAN(3, 3, feature_channels=48, upscale=VARIANTS[ref]).eval()
    torch.save({"params_ema": net.state_dict()}, tmp_path / "w.pth")
    m = restoration.load(ref, weights=tmp_path / "w.pth", device="cpu", dtype="float32")
    img = synthetic_image(17, 23, torch.device("cpu"))
    with torch.inference_mode():
        want = net(img)  # upstream: re-fuses every Conv3XC on each eval call
        raw = m._runner(img)["image"]  # unclamped: random weights saturate the clamp
        exported = m.module()(img)
    torch.testing.assert_close(raw, want, rtol=1e-5, atol=1e-4 * float(want.abs().max()))
    got = m(img).image
    assert got.shape == (1, 3, 17 * VARIANTS[ref], 23 * VARIANTS[ref])
    torch.testing.assert_close(exported, got, rtol=0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(("c", "side"), [(48, 16), (48, 37), (64, 128)])
def test_sr_conv_silu_and_gate_match_unfused(c: int, side: int) -> None:
    """SPAN's conv epilogues: `silu=` equals conv + bias then SiLU; `gate=` equals sr_ops' span_gate residual."""
    import torch.nn.functional as F  # noqa: PLC0415

    from fastforks.kernels import sr_conv, sr_ops  # noqa: PLC0415

    torch.manual_seed(c + side)
    cl = torch.channels_last
    dev = torch.device("cuda")
    lib = sr_conv.load(dev)
    sr_ops.load(dev)
    x = torch.randn(2, c, side, side, device=dev, dtype=torch.float16).to(memory_format=cl)
    skip = torch.randn_like(x)
    weight = (torch.randn(c, c, 3, 3, device=dev) / 24).half().to(memory_format=cl)
    bias = torch.randn(c, device=dev, dtype=torch.float16)

    def out() -> torch.Tensor:
        return torch.empty_like(x)

    plain = lib.conv(x, weight, bias, out(), scale=1.0)
    torch.testing.assert_close(lib.conv(x, weight, bias, out(), silu=True), F.silu(plain), rtol=0.002, atol=0.002)
    torch.testing.assert_close(
        lib.conv(x, weight, bias, out(), gate=skip),
        sr_ops.residual(plain, skip, attention=True),
        rtol=0.002,
        atol=0.002,
    )
    with pytest.raises(ValueError, match=r"."):
        lib.conv(x, weight, bias, out(), silu=True, gate=skip)
