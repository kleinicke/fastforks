"""`import fastforks` sets the switches of AMD's runtime under WSL2 and Windows, before the runtime starts."""

import os
import sys

import pytest
import torch

from fastforks._core import amd_runtime


@pytest.mark.parametrize(
    ("gpu", "user", "maps", "want", "warnings"),
    [
        (True, None, "libamdhip64.so", "1", 0),
        (True, None, "/opt/lib/librocdxg.so.1", "1", 1),  # too late: the runtime has read the variable
        (True, "0", "/opt/lib/librocdxg.so.1", "0", 0),
        (False, None, None, None, 0),  # not WSL2: nothing is read
    ],
)
def test_pauses_are_no_hangs_under_wsl(monkeypatch, tmp_path, caplog, gpu, user, maps, want, warnings):  # noqa: PLR0913, PLR0917
    switch = amd_runtime._WSL_SWITCH
    monkeypatch.setattr(sys, "platform", "linux")
    _environment(monkeypatch, switch, user)
    if gpu:
        (tmp_path / "dxg").touch()
    if maps is not None:
        (tmp_path / "maps").write_text(maps)
    monkeypatch.setattr(amd_runtime, "_GPU", tmp_path / "dxg")
    monkeypatch.setattr(amd_runtime, "_MAPS", tmp_path / "maps")
    for _ in range(2):
        amd_runtime.set_switches()
    assert os.environ.get(switch) == want
    assert len(caplog.messages) == warnings


@pytest.mark.parametrize(
    ("user", "hip", "used", "want", "warnings"),
    [
        (None, "7.17", False, "1", 0),
        (None, "7.17", True, "1", 1),
        (None, None, True, "1", 0),  # an NVIDIA GPU
        ("0", "7.17", True, "0", 0),
    ],
)
def test_copies_keep_their_order_on_windows(monkeypatch, caplog, user, hip, used, want, warnings):  # noqa: PLR0913, PLR0917
    switch = amd_runtime._WINDOWS_SWITCH
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: used)
    _environment(monkeypatch, switch, user)
    for _ in range(2):
        amd_runtime.set_switches()
    assert os.environ.get(switch) == want
    assert len(caplog.messages) == warnings


def _environment(monkeypatch, switch, user):
    monkeypatch.setenv(switch, user or "")  # restores what the call sets
    if user is None:
        monkeypatch.delenv(switch)
