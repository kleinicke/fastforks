"""AllTracker CUDA weight lifetime and autocast precision."""

import gc
import weakref

import pytest
import torch

from fastforks import tracking
from fastforks._core.errors import WeightsError
from fastforks.tracking.models.alltracker import model as at


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("ref", ["alltracker", "alltracker-tiny"])
@torch.inference_mode()
def test_alltracker_releases_repacked_layers(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    build = at.build
    replaced = []

    def remember(ctx):
        net = build(ctx)
        replaced.extend(weakref.ref(m.block) for m in net.modules() if isinstance(m, (at.CNBlock1d, at.CNBlock2d)))
        replaced.extend(
            weakref.ref(head) for head in (net.update_block, net.upsample_weight, net.flow_head, net.visconf_head)
        )
        return net

    monkeypatch.setattr(at, "build", remember)
    try:
        model = tracking.load(ref, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    gc.collect()
    assert replaced
    assert all(layer() is None for layer in replaced)
    runner = model._runner
    assert isinstance(runner, at.Kernels)
    assert runner.net.time_emb.dtype == torch.float32
    assert next(m for m in runner.net.modules() if isinstance(m, torch.nn.Conv2d)).weight.dtype == torch.float16
