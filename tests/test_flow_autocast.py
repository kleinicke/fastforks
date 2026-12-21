"""Portable CUDA flow runners reuse the FP16 weights that autocast would create per update."""

from __future__ import annotations

import pytest
import torch

from fastforks import flow
from fastforks._core.errors import WeightsError
from fastforks.flow.models.flowseek import model as flowseek
from fastforks.flow.models.memfof import model as memfof
from fastforks.flow.models.sea_raft import model as sea_raft


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("ref", ["sea-raft-s", "sea-raft-m", "memfof", "flowseek-t"])
@torch.inference_mode()
def test_stored_flow_weights_match_autocast(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        model = flow.load(ref, mode="portable", device="cuda", dtype="float16")
    except WeightsError as exc:
        pytest.skip(str(exc))
    runner = model._runner
    assert isinstance(runner, (sea_raft.Portable, memfof.Portable, flowseek.Portable))
    assert next(m for m in runner.net.modules() if isinstance(m, torch.nn.Conv2d)).weight.dtype == torch.float16

    def layout_only(net: torch.nn.Module, *, channels_last: bool = True) -> None:
        if channels_last:
            net.to(memory_format=torch.channels_last)

    with monkeypatch.context() as patch:
        for family in (sea_raft, memfof, flowseek):
            patch.setattr(family, "half_weights", layout_only)
        original = flow.load(ref, mode="portable", device="cuda", dtype="float16")

    gen = torch.Generator(device="cuda").manual_seed(67)
    a, b = (torch.rand(2, 3, 273, 337, device="cuda", generator=gen) for _ in range(2))
    expected = original(a, b).flow
    assert torch.equal(model(a, b).flow, expected)
    assert torch.equal(model.module()(a, b), original.module()(a, b))
