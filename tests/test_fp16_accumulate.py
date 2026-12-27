"""The fp16-accumulate flag is refcounted across threads (`_core.half.fp16_accumulate`, portable mode)."""

from __future__ import annotations

import threading

import pytest
import torch

from fastforks._core import half
from fastforks._core.half import fp16_accumulate


def test_fp16_accumulate_threads():
    mm = torch.backends.cuda.matmul
    old = mm.allow_fp16_accumulation
    entered, a_out = threading.Barrier(2), threading.Event()
    seen: dict[str, bool] = {}

    def a() -> None:
        with fp16_accumulate():
            entered.wait()
        a_out.set()

    def b() -> None:
        with fp16_accumulate():
            entered.wait()
            a_out.wait()
            seen["b"] = mm.allow_fp16_accumulation  # A left first: B must still accumulate in fp16

    try:
        mm.allow_fp16_accumulation = False
        threads = [threading.Thread(target=f) for f in (a, b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert seen == {"b": True}
        assert mm.allow_fp16_accumulation is False  # the last one out restores the caller's value
        with fp16_accumulate(), fp16_accumulate():
            assert mm.allow_fp16_accumulation is True
        assert mm.allow_fp16_accumulation is False
    finally:
        mm.allow_fp16_accumulation = old


def test_fp16_accumulate_counts_no_thread_where_entering_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_device: torch.device) -> bool:
        raise RuntimeError

    mm = torch.backends.cuda.matmul
    old = mm.allow_fp16_accumulation
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_initialized", lambda: True)
        m.setattr(half, "half_rate_fp32_acc", fail)
        with pytest.raises(RuntimeError), fp16_accumulate():
            pass
    assert half._acc[0] == 0
    assert mm.allow_fp16_accumulation is old
