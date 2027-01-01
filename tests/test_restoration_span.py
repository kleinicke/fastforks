"""SPAN: the card's variants, the once-fused network against upstream's, export, the caps of `stable`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import synth
from fastforks import restoration
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks._core.errors import KernelUnavailableError, WeightsError
from fastforks.restoration.models.span.net import SPAN
from fastforks.restoration.models.span.params import CAPS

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
    if lib.caps:
        caps = torch.stack((-torch.rand(c), torch.rand(c))).to(dev, torch.float16)
        bias[0] = torch.nan  # stays NaN
        capped = lib.conv(x, weight, bias, out(), scale=1.0).clamp(*caps[:, :, None, None])
        got = lib.conv(x, weight, bias, out(), gate=skip, caps=caps)
        want = sr_ops.residual(capped, skip, attention=True)
        assert got[:, 0].isnan().all()
        torch.testing.assert_close(got, want, rtol=0.002, atol=0.002, equal_nan=True)
    with pytest.raises(ValueError, match=r"."):
        lib.conv(x, weight, bias, out(), silu=True, gate=skip)


def _load(ref: str, **kw: object) -> restoration.RestorationModel:
    try:
        registry.weights(*registry.resolve("restoration", ref), allow_download=False)
        return restoration.load(ref, **kw)
    except (WeightsError, KernelUnavailableError) as e:
        pytest.skip(str(e))


def _photo() -> np.ndarray:
    """The goldens' image: the authors' network turns some spots of it into noise."""
    return synth.image(101, 151)


def _noise(image: torch.Tensor, scale: int) -> int:
    """Input pixels whose upscaled pixels do not average back to them (0.2 off): noise, not detail."""
    x = torch.from_numpy(_photo()).permute(2, 0, 1).float() / 255
    return int(
        ((F.avg_pool2d(image.cpu().float().reshape(-1, *image.shape[-2:]), scale) - x).abs().amax(0) > 0.2).sum()
    )


def test_caps_file() -> None:
    with np.load(CAPS) as z:
        assert sorted(z) == sorted(k for ref in VARIANTS for k in (ref, f"{ref}/bias"))
        for ref in VARIANTS:
            lo, hi = z[ref]
            assert lo.shape == hi.shape == (6, 48)
            assert (lo < hi).all()


@pytest.mark.model
@pytest.mark.parametrize("ref", sorted(VARIANTS))
def test_stable_removes_the_noise(ref: str) -> None:
    """Also for the released file loaded by its path; `stable=False` is the authors' network."""
    m = _load(ref, device="cpu", dtype="float32")
    got, scale = m(_photo()).image, VARIANTS[ref]
    exact = restoration.load(ref, device="cpu", dtype="float32", stable=False)(_photo()).image
    assert _noise(got, scale) * 20 <= _noise(exact, scale)
    path = registry.weights(*registry.resolve("restoration", ref), allow_download=False)[0]
    by_path = restoration.load(path, device="cpu", dtype="float32")(_photo()).image
    torch.testing.assert_close(by_path, got, rtol=0, atol=0)


def _close_to_cpu(ref: str, **kw: object) -> None:
    """The capped network on a device against float32 on the CPU, within the family's GPU limits (golden.toml)."""
    m = _load(ref, **kw)
    image = m(_photo()).image
    got = image.cpu() if isinstance(image, torch.Tensor) else torch.from_numpy(np.array(image))
    want = restoration.load(ref, device="cpu", dtype="float32")(_photo()).image
    err = (got.float() - want).abs().flatten()
    mean, p99 = float(err.mean()), float(err.quantile(0.99))
    assert mean < 0.0034, (kw, mean, p99)
    assert p99 < 0.036, (kw, mean, p99)


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize("ref", sorted(VARIANTS))
def test_stable_on_the_gpu(ref: str, mode: str) -> None:
    _close_to_cpu(ref, device="cuda", mode=mode)


@pytest.mark.model
@pytest.mark.mps
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("ref", sorted(VARIANTS))
def test_stable_on_mps(ref: str, dtype: str) -> None:
    _close_to_cpu(ref, device="mps", mode="portable", dtype=dtype)


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.parametrize(("mode", "dtype"), [("portable", "float32"), ("portable", "float16"), ("kernels", "float16")])
@pytest.mark.parametrize("ref", sorted(VARIANTS))
def test_stable_on_mlx(ref: str, mode: str, dtype: str) -> None:
    _close_to_cpu(ref, device="mlx", mode=mode, dtype=dtype)
