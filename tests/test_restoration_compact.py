"""Real-ESRGAN Compact: the card's variants, the network against upstream's forward, `denoise`, `load(path)`."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pytest
import torch

from fastforks import restoration
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks._core.errors import OptionsError, WeightsError
from fastforks.restoration.models.compact import model
from fastforks.restoration.models.compact.net import SRVGGNetCompact

if TYPE_CHECKING:
    from pathlib import Path


GENERAL, WEAK, ANIME = "realesr-general-x4v3", "realesr-general-wdn-x4v3", "realesr-animevideov3"


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("restoration").values() if c.family == "compact"}
    assert sorted(cards) == sorted([GENERAL, WEAK, ANIME])
    for ref, convs in ((GENERAL, 32), (WEAK, 32), (ANIME, model.ANIME_CONVS)):
        card, variant = cards[ref]
        assert {**card.params, **variant.params} == {"scale": 4, "num_feat": 64, "num_conv": convs}


@dataclasses.dataclass
class _Ctx:
    """What `model._state` reads of a runner's context, each variant with a one-tensor checkpoint."""

    card: Any
    variant: Any
    params: Any
    user_weights: tuple[Path, ...] | None = None

    def state_dict(self, key: str) -> dict[str, torch.Tensor]:
        assert key == "params"
        return {"w": torch.tensor([{GENERAL: 1.0, WEAK: 3.0, ANIME: 5.0}[self.variant.id]])}


def test_denoise_mixes_the_two_general_files() -> None:
    card, variant = registry.resolve("restoration", GENERAL)
    params = model.Params(**card.params, denoise=card.options["denoise"])
    ctx = _Ctx(card, variant, params)
    assert params.denoise == 1
    assert model._state(ctx)["w"] == 1
    for denoise, want in ((0.75, 1.5), (0.0, 3.0)):  # upstream: denoise * general + (1 - denoise) * wdn
        assert model._state(dataclasses.replace(ctx, params=dataclasses.replace(params, denoise=denoise)))["w"] == want
    half = dataclasses.replace(params, denoise=0.5)
    anime = next(v for v in card.variants if v.id == ANIME)
    for other in ({"variant": anime}, {"user_weights": ("w.pth",)}):  # no second file to mix in
        with pytest.raises(OptionsError, match="only for that model"):
            model._state(dataclasses.replace(ctx, params=half, **other))


@pytest.mark.parametrize(("scale", "feat", "convs"), [(4, 64, 32), (4, 64, 16), (2, 16, 3)])
def test_load_file_matches_upstream(tmp_path: Path, scale: int, feat: int, convs: int) -> None:
    torch.manual_seed(0)
    net = SRVGGNetCompact(3, 3, num_feat=feat, num_conv=convs, upscale=scale, act_type="prelu").eval()
    torch.save({"params": net.state_dict()}, tmp_path / "w.pth")
    m = restoration.load(tmp_path / "w.pth", device="cpu", dtype="float32")
    assert m.variant.id == (ANIME if convs == model.ANIME_CONVS else GENERAL)
    img = synthetic_image(17, 23, torch.device("cpu"))
    with torch.inference_mode():
        want = net(img).clamp(0, 1)
        got = m(img).image
        exported = m.module()(img).clamp(0, 1)
    assert got.shape == (1, 3, 17 * scale, 23 * scale)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    torch.testing.assert_close(exported, got, rtol=0, atol=1e-6)


def test_from_checkpoint_rejects_other_configs() -> None:
    sd = SRVGGNetCompact(3, 3, num_feat=8, num_conv=2, upscale=4, act_type="relu").state_dict()
    with pytest.raises(WeightsError, match="PReLU"):
        model.from_checkpoint(sd)
    assert model.from_checkpoint({"conv_first.weight": torch.zeros(64, 3, 3, 3)}) is None
