"""`import fastforks` turns off ROCm's check for hung kernels under WSL2, before AMD's runtime starts."""

import os

import pytest

from fastforks._core import wsl


@pytest.mark.parametrize(
    ("gpu", "user", "maps", "want", "warnings"),
    [
        (True, None, "libamdhip64.so", "1", 0),
        (True, None, "/opt/lib/librocdxg.so.1", "1", 1),  # too late: the runtime has read the variable
        (True, "0", "/opt/lib/librocdxg.so.1", "0", 0),
        (False, None, None, None, 0),  # not WSL2: nothing is read
    ],
)
def test_pauses_are_no_hangs(monkeypatch, tmp_path, caplog, gpu, user, maps, want, warnings):  # noqa: PLR0913, PLR0917
    monkeypatch.setenv(wsl._SWITCH, user or "")  # restores what the call sets
    if user is None:
        monkeypatch.delenv(wsl._SWITCH)
    if gpu:
        (tmp_path / "dxg").touch()
    if maps is not None:
        (tmp_path / "maps").write_text(maps)
    monkeypatch.setattr(wsl, "_GPU", tmp_path / "dxg")
    monkeypatch.setattr(wsl, "_MAPS", tmp_path / "maps")
    for _ in range(2):
        wsl.pauses_are_no_hangs()
    assert os.environ.get(wsl._SWITCH) == want
    assert len(caplog.messages) == warnings
