"""Line art (informative-drawings): the card's variants and the runner's pre- and post-processing around the network."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

from fastforks import edges
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks.edges._ops import _exact_area_levels, to_detect, to_detect_exact_cuda
from fastforks.edges.models.lineart.net import Generator
from fastforks.kernels import cv_resample

if TYPE_CHECKING:
    from pathlib import Path


def test_card() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("edges").values() if c.family == "lineart"}
    assert sorted(cards) == ["lineart", "lineart-coarse"]
    card = cards["lineart"][0]
    assert card.licence.code == "MIT"
    assert card.options["short_side"] == 512


@pytest.mark.slow
def test_matches_lineart_detector(tmp_path: Path) -> None:
    """`LineartDetector.__call__` in float at a detect size equal to the image size: `1 - net(x / 255)`."""
    torch.manual_seed(0)
    net = Generator(3, 1, 3).eval()
    torch.save(net.state_dict(), tmp_path / "w.pth")
    m = edges.load("lineart", weights=tmp_path / "w.pth", device="cpu", dtype="float32", short_side=64)
    img = synthetic_image(64, 128, torch.device("cpu"))
    with torch.inference_mode():
        want = 1 - net((img * 255).round() / 255)[0, 0]
        got = m(img).edges[0]
        exported = m.module()(img)[0]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    torch.testing.assert_close(exported, got, rtol=0, atol=1e-6)


@pytest.mark.parametrize("fast_levels", [False, True])
def test_cubic_resize_selects_available_kernel(monkeypatch: pytest.MonkeyPatch, *, fast_levels: bool) -> None:
    lib = Mock(symbols={"cv_cubic", "cv_cubic_lv"} if fast_levels else {"cv_cubic"})
    monkeypatch.setattr(cv_resample, "load", lambda _: lib)
    x = torch.zeros(1, 3, 5, 6)
    cv_resample.resize(x, 9, 12, "cubic")
    args = lib.launch.call_args.args
    assert args[0] == ("cv_cubic_lv" if fast_levels else "cv_cubic")
    if not fast_levels:
        assert args[-2] == 1
    cv_resample.resize(x, 9, 12, "cubic", levels=False)
    assert lib.launch.call_args.args[0] == "cv_cubic"
    assert lib.launch.call_args.args[-2] == 0


def test_area_level_rounding_guard() -> None:
    assert _exact_area_levels(1080, 1920, 512, 896)
    assert _exact_area_levels(1920, 1080, 896, 512)
    assert not _exact_area_levels(720, 1280, 512, 896)
    assert not _exact_area_levels(2160, 3840, 512, 896)
    assert not _exact_area_levels(1081, 1919, 512, 896)


@pytest.mark.gpu
@pytest.mark.parametrize(("h", "w"), [(1080, 1920), (720, 1280), (481, 853)])
def test_lineart_resize_preserves_integer_levels(h: int, w: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    torch.manual_seed(316)
    x = torch.rand(2, 3, h, w, device="cuda")
    x[1].mul_(255).floor_().add_(0.5).div_(255)
    assert torch.equal(to_detect_exact_cuda(x, 512), to_detect(x, 512))
