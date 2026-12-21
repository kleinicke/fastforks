"""CUDA graphs of the classification families (`libnet.Kernels`): replay == eager, shapes, release."""

from __future__ import annotations

import sys
from typing import Any

import pytest
import torch

from fastforks import classification
from fastforks._core.errors import WeightsError
from fastforks.shared.cuda_graphs import count_replays, graph_request

# fx-traced CNNs (including StarNet), ViT (fused attention), Swin (window masks), TinyViT (its own kernels runner)
REFS = ["mobilenet_v2.tv2_in1k@1", "vit_base_patch16_224.augreg2_in21k_ft_in1k@1",
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k@1", "tiny_vit_5m_224.dist_in22k_ft_in1k@1",
        "starnet_s1.in1k@1", "convnext_tiny.fb_in1k@1"]  # fmt: skip

pytestmark = [pytest.mark.model, pytest.mark.gpu]


def _load(ref: str) -> classification.ClassificationModel:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        return classification.load(ref, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")


def _eager(r: Any, x: torch.Tensor) -> torch.Tensor:
    g = r._graphs
    pixels, g.pixels = g.pixels, 0
    try:
        return r(x)["logits"]
    finally:
        g.pixels = pixels


@pytest.mark.parametrize(("ref", "dtype"), [("mobilenet_v2.tv2_in1k@1", "float16"), ("starnet_s1.in1k@1", "float32")])
@pytest.mark.usefixtures("graph_lifecycle")
def test_portable_only_captures_admitted_crops(ref: str, dtype: str) -> None:
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("local graph calibration requires Linux CUDA")
    try:
        model = classification.load(ref, mode="portable", device="cuda", dtype=dtype)
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")

    runner = model._runner
    gen = torch.Generator("cuda").manual_seed(7)
    x, y = (torch.rand(1, 3, 224, 224, device="cuda", generator=gen) for _ in range(2))
    with graph_request(allow_replay=False):
        expected = [model(t).logits.clone() for t in (x, y)]
        assert runner._graphs is None
    with count_replays() as replays:
        model(x)
        first = model(x).logits
        second = model(y).logits
        assert replays[0] == 2  # capture and subsequent replay
    assert torch.equal(first, expected[0])
    assert torch.equal(second, expected[1])
    with graph_request(allow_replay=False), count_replays() as denied:
        assert torch.equal(model(x).logits, expected[0])
        assert not denied[0]
    cache = runner._graphs.cache
    model.release_graphs()
    assert not cache.graphs
    assert runner._graphs is None  # the next admitted call calibrates afresh


@pytest.mark.parametrize("ref", REFS)
@pytest.mark.usefixtures("graph_lifecycle")
def test_replay_matches_eager(ref: str) -> None:
    model = _load(ref)
    r = model._runner
    g = r._graphs
    assert g.cache is not None
    gen = torch.Generator("cuda").manual_seed(0)
    x, y, z = (torch.randn(b, 3, 224, 224, device="cuda", generator=gen) for b in (1, 1, 2))
    eager = _eager(r, x)
    r(x)  # first call: eager
    assert not g.cache.graphs
    first = r(x)["logits"]  # second call: captures
    assert len(g.cache.graphs) == 1
    second = r(y)["logits"]  # replay with new data; `first` must not change
    torch.testing.assert_close(first, eager, rtol=0, atol=0)
    torch.testing.assert_close(second, _eager(r, y), rtol=0, atol=0)
    assert first.data_ptr() != second.data_ptr()
    for _ in range(2):  # doubled batch: release the smaller graph before capturing this shape
        two = r(z)["logits"]
    assert len(g.cache.graphs) == 1
    assert next(iter(g.cache.graphs.values()))[1][0].shape == z.shape
    torch.testing.assert_close(two, _eager(r, z), rtol=0, atol=0)
    # past the runner's pixel limit (the big-input path, cudnn_hacc in `libnet.Kernels`) the call stays eager
    big = torch.randn(max(8, g.pixels // 224**2 + 1), 3, 224, 224, device="cuda", generator=gen)
    for _ in range(3):
        r(big)
    assert not g.cache.graphs
    model.release_graphs()
    assert not g.cache.graphs
    torch.testing.assert_close(r(x)["logits"], eager, rtol=0, atol=0)


@pytest.mark.usefixtures("graph_lifecycle")
@pytest.mark.parametrize(
    "ref",
    [
        "vit_base_patch16_224.augreg2_in21k_ft_in1k@1",
        "deit_base_patch16_224.fb_in1k@1",
        "dinov2_vitl14_lc@1",
        "wd-convnext-tagger-v3@1",
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k@1",
        "convnextv2_base.fcmae_ft_in22k_in1k@1",
        "falconsai-nsfw-vit@1",
    ],
)
def test_disabled_replay_matches_capture(ref: str) -> None:
    """The graph eligibility of an input must not change single-image classifier logits on SM120."""
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("needs SM120")
    model = _load(ref)
    runner = model._runner
    side = model.variant.io.crop or model.variant.io.resize
    x = torch.randn(1, 3, side, side, device="cuda", generator=torch.Generator("cuda").manual_seed(7))
    with graph_request(allow_replay=False):
        eager = runner(x)["logits"]
    runner(x)
    replay = runner(x)["logits"]
    assert runner._graphs.cache.graphs
    torch.testing.assert_close(replay, eager, rtol=0, atol=0)


@pytest.mark.parametrize("ref", ["resnet18.tv_in1k@1", "resnet50.tv2_in1k@1", "resnet152.tv2_in1k@1", *REFS[:2]])
def test_large_classification_resize(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The measured single-crop path keeps the same results as torch at both input sizes."""
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("needs SM120")
    model = _load(ref)
    active = not ref.startswith("resnet152.")
    assert (model._resize is not None) == active
    for h, w in [(480, 640), (2160, 3840)]:
        image = torch.rand(3, h, w, device="cuda", generator=torch.Generator("cuda").manual_seed(7))
        with monkeypatch.context() as patch:
            patch.setattr(model, "_resize", None)
            expected = model(image).logits.clone()
        actual = model(image).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("side", [224, 384])
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_coatnet_high_contrast_patterns_are_finite(side: int, mode: str) -> None:
    """The two in12k RMLP-2 checkpoints overflowed inside MBConv on valid RGB images."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    ref = f"coatnet_rmlp_2_rw_{side}.sw_in12k_ft_in1k@1"
    try:
        model = classification.load(ref, mode=mode, device="cuda", dtype="float16")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    axis = torch.arange(side, device="cuda")
    for step in (1, 4):
        cells = axis // step
        board = ((cells[:, None] + cells[None, :]) % 2).float()
        image = torch.stack([board, 1 - board, board] if step == 4 else [board] * 3)
        assert torch.isfinite(model(image[None]).logits).all()
        assert torch.isfinite(model(torch.stack([image, image, image])).logits).all()
