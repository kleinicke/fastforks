"""A call gives the same result, and keeps its CUDA graphs, whatever the process has set in PyTorch."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

import fastforks
from fastforks.shared.cuda_graphs import count_replays

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow]
REFS = {"kernels": "deit_base_patch16_224.fb_in1k", "portable": "resnet18.tv_in1k"}


@contextlib.contextmanager
def _setting(name: str) -> Generator[None]:
    cudnn, dtype = torch.backends.cudnn, torch.get_default_dtype()
    try:
        if name == "float64":
            torch.set_default_dtype(torch.float64)
        elif name == "device":
            torch.set_default_device("cuda")
        elif name == "benchmark":
            cudnn.benchmark = True
        else:
            torch.set_float32_matmul_precision("high")
        yield
    finally:
        torch.set_default_dtype(dtype)
        torch.set_default_device(None)
        cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")


@pytest.mark.parametrize("setting", ["float64", "device", "benchmark", "precision"])
@pytest.mark.parametrize("mode", REFS)
def test_call_ignores_the_callers_defaults(mode: str, setting: str) -> None:
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, (224, 224, 3), np.uint8)
    pixels = torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(0), dtype=torch.float32).cuda()
    model = fastforks.load(REFS[mode], mode=mode, device="cuda")
    want = [model(x).logits.clone() for x in (photo, pixels)]
    with _setting(setting):
        fresh = fastforks.load(REFS[mode], mode=mode, device="cuda")
        for m in (model, fresh):
            for x, w in zip((photo, pixels), want, strict=True):
                got = m(x).logits
                assert got.dtype is w.dtype
                torch.testing.assert_close(got, w, rtol=0, atol=2e-2)
        with count_replays() as replays:
            for _ in range(20):
                model(photo)
                torch.cuda.synchronize()
        if sys.platform == "linux" and mode == "portable":  # the ViT keeps the GPU busy without one
            assert replays[0] > 0
        assert torch.get_default_dtype() is (torch.float64 if setting == "float64" else torch.float32)
        assert torch.get_default_device().type == ("cuda" if setting == "device" else "cpu")
        assert torch.backends.cudnn.benchmark == (setting == "benchmark")


def test_a_changed_precision_drops_the_graphs() -> None:
    """A graph replays the settings of its capture."""
    model = fastforks.load(REFS["portable"], mode="portable", device="cuda")
    x = torch.rand(1, 3, 224, 224)

    def replays() -> int:
        with count_replays() as count:
            model(x)
            torch.cuda.synchronize()
        return count[0]

    for _ in range(20):
        replays()
    if sys.platform == "linux":
        assert replays()
    with _setting("precision"):
        assert not replays()


def test_deterministic_mode_says_that_it_costs_the_graphs(caplog: pytest.LogCaptureFixture) -> None:
    from fastforks._core import model as core  # noqa: PLC0415

    core._warn_no_graphs.cache_clear()
    model = fastforks.load(REFS["portable"], mode="portable", device="cuda")
    old = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        for _ in range(2):
            model(torch.rand(1, 3, 224, 224))
    finally:
        torch.backends.cudnn.deterministic = old
    if sys.platform == "linux":
        assert [r.message.split()[0] for r in caplog.records if "CUDA graphs" in r.message] == [
            "torch.backends.cudnn.deterministic"
        ]
