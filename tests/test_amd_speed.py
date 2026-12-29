"""The bursts of writes that keep an AMD GPU at its high speed: when they are sent."""

from __future__ import annotations

import pytest
import torch

from fastforks._core import kernels, model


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


def test_large_scratch_kernels_first_run_on_an_idle_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """PyTorch's attention and `topk`: a wait before and after, none in a graph capture."""
    waits, capturing = [], False
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: waits.append(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    x = torch.rand(1, 2, 5, 8)
    with torch.inference_mode(), kernels.idle_for_scratch():
        y = (x + 1).softmax(-1)
        assert not waits
        torch.nn.functional.scaled_dot_product_attention(y, y, y)
        assert len(waits) == 2
        torch.nn.functional.scaled_dot_product_attention(y, y, y)
        assert len(waits) == 2, "the queue has the memory"
        assert torch.equal(y.topk(3).values, y.sort(descending=True).values[..., :3])
        assert len(waits) == 4
        capturing = True
        y.topk(2)
    assert len(waits) == 4


def test_new_input_shapes_wait_for_scratch_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first two sessions of a model and of every new combination of input shapes."""
    monkeypatch.setattr(torch.version, "hip", "7", raising=False)
    monkeypatch.setattr(model, "idle_for_scratch", lambda: "idle")
    m = object.__new__(model.Model)
    m._runner, m._shapes, m._new_shapes, m._result_device = object(), set(), 2, None
    m.device = torch.device("cuda")
    m._arrays = False

    def idle(*args: object, **kwargs: object) -> list[bool]:
        model._note_shapes(m, args, kwargs)
        return [m._scratch() == "idle" for _ in range(3)]

    small, large = torch.zeros(4, 4), torch.zeros(8, 8)
    assert idle(small) == [True, True, False]
    assert idle(small) == [False] * 3
    assert idle(large) == idle(small, mask=small) == [True, True, False]
    assert idle(large) == [False] * 3
