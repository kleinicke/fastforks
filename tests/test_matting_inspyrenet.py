"""InSPyReNet: the card's variants, the OpenCV shim and the runner's pre- and post-processing around the network."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks import matting
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks.matting.models.inspyrenet.model import _assign_checkpoint
from fastforks.matting.models.inspyrenet.net import InSPyReNet_SwinB, _cv2

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks.matting._runner import Context


def test_card() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("matting").values() if c.family == "inspyrenet"}
    assert sorted(cards) == ["inspyrenet", "inspyrenet-fast"]
    for vid, size in {"inspyrenet": 1024, "inspyrenet-fast": 384}.items():
        card, variant = cards[vid]
        assert card.licence.code == card.licence.weights == "MIT"
        assert {**card.params, **variant.params}["size"] == size


def test_mapped_checkpoint_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    params = SimpleNamespace(
        mode="kernels",
        device=torch.device("cuda:0"),
        dtype="float16",
        variant=SimpleNamespace(ref="inspyrenet@1"),
        user_weights=None,
        user_state=None,
    )
    ctx = cast("Context", params)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    assert _assign_checkpoint(ctx)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    assert not _assign_checkpoint(ctx)
    params.variant.ref = "inspyrenet-fast@1"
    assert _assign_checkpoint(ctx)
    params.user_weights = ("custom",)
    assert not _assign_checkpoint(ctx)


@pytest.mark.parametrize("k", [5, 7, 9, 17])
def test_cv2_shim(k: int) -> None:
    np.testing.assert_allclose(_cv2.getGaussianKernel(k, 1), cv2.getGaussianKernel(k, 1), rtol=1e-12, atol=0)
    want = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    np.testing.assert_array_equal(_cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (k, k)), want)


@pytest.mark.slow
def test_matches_remover(tmp_path: Path) -> None:
    """`Remover.process` on float tensors: resize to 384, ImageNet, network (sigmoid, min-max), bilinear back."""
    torch.manual_seed(0)
    net = InSPyReNet_SwinB(depth=64, pretrained=False, base_size=[384, 384], threshold=None).eval()
    torch.save(net.state_dict(), tmp_path / "w.pth")
    m = matting.load("inspyrenet-fast", weights=tmp_path / "w.pth", device="cpu", dtype="float32")
    img = synthetic_image(45, 67, torch.device("cpu"))
    x = F.interpolate(img, (384, 384), mode="bilinear", antialias=True)
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    with torch.inference_mode():
        pred = net((x - mean[:, None, None]) / std[:, None, None])
        want = F.interpolate(pred, (45, 67), mode="bilinear", align_corners=True)[0, 0]
        got = m(img).alpha[0]
        exported = m.module()(img)[0]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    torch.testing.assert_close(exported, got, rtol=0, atol=1e-6)


def test_sica_float32_context() -> None:
    """The fp16 runner's `SICA` override (context in float32) is upstream's forward, here both in float32."""
    from fastforks.matting.models.inspyrenet.model import _sica  # noqa: PLC0415
    from fastforks.matting.models.inspyrenet.net.modules.attention_module import SICA  # noqa: PLC0415

    torch.manual_seed(0)
    for lmap_in in (False, True):
        m = SICA(16, depth=8, base_size=[32, 32], stage=2, lmap_in=lmap_in).eval()
        x, smap, lmap = torch.randn(2, 16, 8, 8), torch.randn(2, 1, 4, 4), torch.randn(2, 1, 4, 4)
        args = (x, smap, lmap if lmap_in else None)
        with torch.inference_mode():
            for got, want in zip(_sica(m, *args), m(*args), strict=True):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 GEMM with float32 output needs CUDA")
def test_context_channels_last() -> None:
    """`_context` reads a channels-last `f` in place: upstream's NCHW `f.view(b, n, -1)` product, float32 sums."""
    from fastforks.matting.models.inspyrenet.model import _context  # noqa: PLC0415

    torch.manual_seed(0)
    for b, ctx, c, h, w in ((1, 5, 64, 32, 64), (2, 3, 128, 64, 32), (1, 5, 24, 6, 10)):  # last: C does not divide n
        f = torch.randn(b, c, h, w, device="cuda", dtype=torch.float16)
        pr = torch.rand(b, ctx, h * w, device="cuda", dtype=torch.float16)
        want = torch.bmm(pr.float(), f.float().view(b, h * w, -1))
        got = _context(pr, f.contiguous(memory_format=torch.channels_last))
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-3)
        torch.testing.assert_close(_context(pr, f), want, rtol=1e-4, atol=1e-3)


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.slow
def test_fast_kernel_replay_releases_the_only_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """The portable runner also supports capture. Kernels must never nest its cache."""
    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("needs Linux CUDA")
    from fastforks._core import linux_graph_defaults  # noqa: PLC0415
    from fastforks.matting.models.inspyrenet.model import Kernels  # noqa: PLC0415
    from fastforks.shared.cuda_graphs import count_replays, graph_request  # noqa: PLC0415

    model = matting.load("inspyrenet-fast", mode="kernels", device="cuda")
    runner = cast("Kernels", model._runner)
    frames = torch.rand(2, 3, 224, 224, device="cuda").split(1)
    with graph_request(allow_replay=False):
        expected = [model(frame).alpha.clone() for frame in frames]
    monkeypatch.setattr(linux_graph_defaults, "allows", lambda *_: True)
    for _ in range(2):
        with count_replays() as replays:
            actual = [model(frame).alpha for frame in (*frames, *frames)]
        assert replays[0] > 0
        assert runner._graphs is None
        for result, target in zip(actual, expected * 2, strict=True):
            assert torch.equal(result, target)
        model.release_graphs()
        assert runner.graphs.cache is not None
        assert not runner.graphs.cache.graphs
        assert runner._prepared_geometry is None
