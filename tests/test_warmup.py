"""The CUDA warm-up thread: runs once per device, calls wait for it, and failures stay silent."""

from __future__ import annotations

import contextlib
import sys
import threading
import time

import pytest
import torch

from fastforks._core import warmup


def test_wait_without_a_warm_up_returns() -> None:
    warmup.wait(torch.device("cuda", 97))


def test_a_failing_warm_up_is_silent(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def boom(device: torch.device, stop: object) -> None:
        msg = f"no {device}"
        raise RuntimeError(msg)

    monkeypatch.setattr(warmup, "_ops", boom)
    monkeypatch.setattr(warmup, "_threads", {})
    with caplog.at_level("DEBUG", logger="fastforks"):
        warmup.start(torch.device("cuda", 98))
        warmup.wait(torch.device("cuda", 98))
    assert "no cuda:98" in caplog.text
    assert not warmup._threads[98][0].is_alive()


def test_runs_once_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(warmup, "_ops", lambda device, _stop: calls.append(device))
    monkeypatch.setattr(warmup, "_threads", {})
    for _ in range(3):
        warmup.start(torch.device("cuda", 99))
        warmup.wait(torch.device("cuda", 99))
    assert calls == [torch.device("cuda", 99)]


def test_wait_skips_the_remaining_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    started, done = threading.Event(), []

    def steps(device: torch.device) -> list:
        def first() -> None:
            started.set()
            time.sleep(0.2)
            done.append(1)

        return [first, lambda: done.append(2)]

    monkeypatch.setattr(warmup, "_steps", steps)
    monkeypatch.setattr(warmup.torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(warmup.torch.cuda, "synchronize", lambda _d: None)
    monkeypatch.setattr(warmup, "_threads", {})
    freed = []
    monkeypatch.setattr(warmup, "_release", lambda _d: freed.append(threading.get_ident()))
    warmup.start(torch.device("cuda", 96))
    started.wait()
    assert not freed
    warmup.wait(torch.device("cuda", 96))
    assert done == [1]
    # Freed once, by the waiting thread: clearing the cuBLAS workspaces next to a model build's matmuls (another
    # thread) broke them (NLF's localizer field: wrong weights, CUBLAS_STATUS_INTERNAL_ERROR, illegal addresses).
    assert freed == [threading.get_ident()]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_the_ops_run_on_the_gpu() -> None:
    warmup._ops(torch.device("cuda", 0), threading.Event())
    a = torch.ones(8, 8, device="cuda", dtype=torch.float16)
    assert (a @ a).eq(8).all()


def test_prime_creates_the_context_of_the_load_device_only(monkeypatch: pytest.MonkeyPatch) -> None:
    retained, released = [], []
    monkeypatch.setattr(warmup, "_primes", {})
    monkeypatch.setattr(warmup, "_cuda_torch", lambda: True)
    monkeypatch.setattr(warmup, "_retain", lambda index, out: (retained.append(index), out.append(index)))
    driver = type("Driver", (), {"cuDevicePrimaryCtxRelease_v2": staticmethod(released.append)})
    monkeypatch.setattr(warmup, "_driver", driver)
    monkeypatch.setattr(sys, "platform", "linux")  # `prime` does nothing on macOS
    warmup.prime("cuda:1")  # torch is imported here: a torch set up first may have created contexts itself
    assert not retained
    monkeypatch.delitem(sys.modules, "torch")
    for device in ("cpu", "mps", "mlx", "cuda:x", torch.device("cuda")):
        warmup.prime(device)
    assert not retained
    warmup.prime(" CUDA:1 ")
    warmup.prime("cuda:1")  # once per device
    warmup.primed(torch.device("cuda", 1))
    assert (retained, released) == ([1], [])  # the load's own context stays (torch uses it)
    warmup.prime(None)  # the default: device 0
    warmup.primed(torch.device("cpu"))  # a CPU load releases it
    assert (retained, released) == ([1, 0], [0])
    assert not warmup._primes
