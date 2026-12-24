"""`NanCheck`: which calls are looked at, and the one warning."""

from __future__ import annotations

import logging

import pytest
import torch

from fastforks._core.nan_check import NanCheck


class _Output:
    """A CUDA tensor's face on a CPU tensor."""

    is_cuda = True
    device = "cuda"

    def __init__(self, x: float, looked: list[int]) -> None:
        self.x, self.looked = x, looked

    def is_floating_point(self) -> bool:
        return True

    def sum(self, dtype: torch.dtype) -> torch.Tensor:
        self.looked.append(1)
        return torch.tensor([1.0, self.x], dtype=dtype).sum()


class _Event:
    def record(self, _stream: object) -> None: ...
    def synchronize(self) -> None: ...
    def query(self) -> bool:
        return True


@pytest.fixture
def cpu_events(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **_pin: empty(*a))
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: None)


@pytest.mark.usefixtures("cpu_events")
def test_calls_at_powers_of_two_are_looked_at(caplog: pytest.LogCaptureFixture) -> None:
    check, looked = NanCheck("net@1", "depth"), []
    per_call = []
    for _ in range(20):
        looked.clear()
        check([_Output(2.0, looked), torch.ones(2), torch.zeros(1, dtype=torch.long)])
        per_call.append(len(looked))
    assert [i + 1 for i, n in enumerate(per_call) if n] == [1, 2, 4, 8, 16]
    assert not caplog.messages


@pytest.mark.usefixtures("cpu_events")
def test_nan_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="fastforks.depth"):
        check = NanCheck("net@1", "depth")
        check([_Output(float("nan"), [])])
        assert len(caplog.messages) == 1  # the first call waits for the answer
        assert "net@1: the output has NaN values" in caplog.messages[0]
        for _ in range(8):
            check([_Output(float("nan"), [])])
        assert len(caplog.messages) == 1
        late = NanCheck("late@1", "depth")
        for x in (1.0, float("nan"), 1.0):  # found by the call after it
            late([_Output(x, [])])
    assert len(caplog.messages) == 2
    assert caplog.messages[1].startswith("late@1")


@pytest.mark.gpu
def test_nan_in_a_cuda_map(caplog: pytest.LogCaptureFixture) -> None:
    x = torch.ones(1, 480, 640, device="cuda", dtype=torch.float16)
    NanCheck("fine@1", "depth")([x * 60000])  # its float16 sum would overflow
    assert not caplog.messages
    x[0, 3, 4] = torch.nan
    NanCheck("net@1", "depth")([x])
    assert len(caplog.messages) == 1
