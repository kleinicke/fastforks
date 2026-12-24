"""`NanCheck`: which calls are looked at, and the one warning."""

from __future__ import annotations

import logging

import pytest
import torch

from fastforks._core import nan_check
from fastforks._core.nan_check import NanCheck


class _Output:
    """A CUDA tensor's face on a CPU tensor."""

    is_cuda = True

    def __init__(self, x: float, looked: list[str]) -> None:
        self.x, self.looked = torch.tensor([1.0, x]), looked

    def is_floating_point(self) -> bool:
        return True

    def numel(self) -> int:
        return 2

    def cpu(self) -> torch.Tensor:
        self.looked.append("cpu")
        return self.x

    def sum(self, dtype: torch.dtype) -> torch.Tensor:
        self.looked.append("gpu")
        return self.x.sum(dtype=dtype)


@pytest.mark.parametrize("where", ["cpu", "gpu"])
def test_calls_at_powers_of_two_are_looked_at(
    where: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(nan_check, "_COPIED", 2 if where == "cpu" else 1)
    check, looked = NanCheck("net@1", "depth"), []
    per_call = []
    for _ in range(20):
        looked.clear()
        check([_Output(2.0, looked), torch.ones(2), torch.zeros(1, dtype=torch.long)])
        per_call.append(list(looked))
    assert {i + 1: n for i, n in enumerate(per_call) if n} == {i: [where] for i in (1, 2, 4, 8, 16)}
    assert not caplog.messages


def test_nan_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="fastforks.depth"):
        check = NanCheck("net@1", "depth")
        check([_Output(1.0, []), _Output(float("nan"), [])])
        assert len(caplog.messages) == 1
        assert "net@1: the output has NaN values" in caplog.messages[0]
        for _ in range(8):
            check([_Output(float("nan"), [])])
    assert len(caplog.messages) == 1


@pytest.mark.gpu
def test_nan_in_a_cuda_map(caplog: pytest.LogCaptureFixture) -> None:
    x = torch.ones(1, 480, 640, device="cuda", dtype=torch.float16)
    NanCheck("fine@1", "depth")([x * 60000])  # its float16 sum would overflow
    assert not caplog.messages
    x[0, 3, 4] = torch.nan
    NanCheck("net@1", "depth")([x])
    assert len(caplog.messages) == 1
