"""The bursts of writes that keep an AMD GPU at its high speed: when they are sent."""

from __future__ import annotations

import pytest
import torch

from fastforks._core import model


@pytest.fixture(autouse=True)
def _no_calls_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model, "_AMD_CALLS", {})


def test_single_calls_send_no_burst() -> None:
    """The first call, and calls more than 2 s apart."""
    assert [t for t in (0.0, 3.0, 6.0) if model._amd_burst_due(0, t)] == []


def test_a_running_model_sends_one_every_half_second() -> None:
    """Calls every 0.125 s for 2 s: from the second call on, every 0.5 s; each GPU on its own."""
    calls = [i / 8 for i in range(17)]
    assert [t for t in calls if model._amd_burst_due(0, t)] == [0.125, 0.625, 1.125, 1.625]
    assert not model._amd_burst_due(1, 2.0)


def test_no_burst_inside_a_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller's own graph would replay it."""
    sent = []
    monkeypatch.setattr(model, "_amd_burst_due", lambda *_: True)
    monkeypatch.setattr(torch, "ones", lambda *_, **__: sent.append(1) or torch.zeros(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    model._keep_amd_speed(torch.device("cuda", 0))
    assert not sent
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    model._keep_amd_speed(torch.device("cuda", 0))
    assert sent == [1]
