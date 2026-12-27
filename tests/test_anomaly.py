"""Anomaly inspector: memory bank, coreset, scoring, save / load (a stand-in features model, no weights)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fastforks._core.errors import InputError
from fastforks.features import anomaly


class _Net:
    """Patch features = the 4x4 block means of the image (3 channels), stride 4."""

    stride = 4
    variant = SimpleNamespace(ref="stub@1")

    def __call__(self, x, *, size, layers=()):  # noqa: ARG002
        f = torch.nn.functional.adaptive_avg_pool2d(
            torch.nn.functional.interpolate(x, size, mode="bilinear"), (size[0] // 4, size[1] // 4)
        )
        return SimpleNamespace(feature_map=lambda _layer=None: f)


def _normal(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.full((3, 32, 48), 0.5)
    x[0, :, ::8] = 0.9
    return (x + 0.01 * torch.randn(3, 32, 48, generator=g)).clamp(0, 1)


def test_fit_score_save_load(tmp_path: Path) -> None:
    bank = anomaly.fit([_normal(i) for i in range(3)], model=_Net(), size=32, device="cpu")
    assert bank.shots == 3
    assert bank.features.shape == (3 * 8 * 12, 3)
    assert bank.threshold is not None
    bad = _normal(9).clone()
    bad[:, 8:20, 24:40] = torch.tensor([0.0, 0.9, 0.1])[:, None, None]
    good, hit = bank.score(_normal(7)), bank.score(bad)
    assert hit.heatmap.shape == (32, 48)
    assert hit.score > 5 * good.score
    assert hit.heatmap[8:20, 24:40].mean() > 3 * hit.heatmap[:6].mean()
    assert hit.score > bank.threshold >= 0
    bank.save(tmp_path / "b.safetensors")
    again = anomaly.load(tmp_path / "b.safetensors", device="cpu")
    assert (again.model, again.size, again.shots, again.threshold) == (bank.model, bank.size, 3, bank.threshold)
    assert torch.equal(again.features, bank.features)


def test_threshold_with_a_coreset_needs_few_selections(monkeypatch: pytest.MonkeyPatch) -> None:
    """At most five selections for the threshold, however many images; every image is scored without its own patches."""
    imgs = [_normal(i) for i in range(12)]
    full = anomaly.fit(imgs, model=_Net(), size=32, device="cpu")
    sizes = []
    select = anomaly._coreset
    monkeypatch.setattr(anomaly, "_coreset", lambda bank, *a: sizes.append(len(bank)) or select(bank, *a))
    bank = anomaly.fit(imgs, model=_Net(), size=32, coreset=0.25, device="cpu")
    patches = 8 * 12
    assert sorted(sizes) == [9 * patches, 9 * patches, 10 * patches, 10 * patches, 10 * patches, 12 * patches]
    assert full.threshold is not None
    assert bank.threshold is not None
    assert full.threshold <= bank.threshold < 3 * full.threshold


def test_coreset_methods_and_errors(tmp_path: Path) -> None:
    imgs = [_normal(i) for i in range(2)]
    for method in ("greedy", "random"):
        bank = anomaly.fit(imgs, model=_Net(), size=32, coreset=0.25, method=method, device="cpu")  # type: ignore[arg-type]
        assert len(bank.features) == round(0.25 * bank.patches)
    assert len(anomaly.fit(imgs, model=_Net(), size=32, coreset=10, device="cpu").features) == 10
    one = anomaly.fit(imgs[:1], model=_Net(), size=32, device="cpu")
    assert one.threshold is None
    with pytest.raises(InputError, match="at least one"):
        anomaly.fit([], model=_Net())
    with pytest.raises(InputError, match="coreset"):
        anomaly.fit(imgs, model=_Net(), size=32, coreset=1.5, device="cpu")
    with pytest.raises(InputError, match="one image"):
        one.score(torch.rand(2, 3, 32, 48))
    save_file({"x": torch.zeros(1)}, str(tmp_path / "x.safetensors"))
    with pytest.raises(InputError, match="not an anomaly bank"):
        anomaly.load(str(tmp_path / "x.safetensors"))


def test_fit_uses_every_frame_of_a_batch_and_rejects_a_bare_path() -> None:
    batch = torch.stack([_normal(i) for i in range(3)])
    bank = anomaly.fit([batch], model=_Net(), size=32, device="cpu")
    assert bank.shots == 3
    assert bank.features.shape == (3 * 8 * 12, 3)
    assert bank.threshold is not None
    for bare in ("good.jpg", Path("good.jpg")):
        with pytest.raises(InputError, match="list of images"):
            anomaly.fit(bare, model=_Net(), device="cpu")  # type: ignore[arg-type]


def test_fit_follows_the_device_of_a_loaded_model() -> None:
    net = _Net()
    net.device = torch.device("cpu")  # type: ignore[attr-defined]
    assert anomaly.fit([_normal(0)], model=net, size=32).features.device.type == "cpu"


def test_load_reports_a_bank_with_missing_metadata(tmp_path: Path) -> None:
    save_file({"features": torch.zeros(2, 3)}, str(tmp_path / "x.safetensors"), metadata={"model": "m"})
    with pytest.raises(InputError, match="not an anomaly bank"):
        anomaly.load(tmp_path / "x.safetensors", device="cpu")


def test_threshold_is_computed_against_the_thinned_bank() -> None:
    imgs = [_normal(i) for i in range(4)]
    bank = anomaly.fit(imgs, model=_Net(), size=32, coreset=0.05, device="cpu")
    assert bank.threshold is not None
    # every training image is scored at or below the threshold only if the threshold saw the same thinning
    assert max(bank.score(i).score for i in imgs) <= bank.threshold * 1.5 + 1e-6
