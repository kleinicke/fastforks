"""The lazy module stand-in."""

from __future__ import annotations

import subprocess
import sys

import pytest

from fastforks._core.lazy import lazy


def test_missing_module_names_the_fix() -> None:
    """A stand-in whose module is not installed raises an ImportError that says what to do."""
    standin = lazy("fastforks_no_such_module")
    with pytest.raises(ImportError, match="not installed"):
        standin.anything  # noqa: B018


def test_importing_ocr_and_stereo_leaves_pillow_unimported() -> None:
    """Array inputs never need Pillow, so importing these task APIs must not pay for it."""
    script = "import sys, fastforks.ocr, fastforks.stereo; assert 'PIL' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr


def test_every_contract_resolves_without_mlx() -> None:
    """A model's module imports on a machine without MLX: the ComfyUI pack reads every card's contract at start-up."""
    import fastforks  # noqa: PLC0415 - the whole registry

    try:
        import mlx.core  # noqa: F401, PLC0415
    except ImportError:
        pass
    else:
        pytest.skip("MLX is installed: the contracts would resolve anyway")
    broken = {}
    for mid in fastforks.list_models():
        try:
            fastforks.model_card(mid).contract()
        except Exception as err:  # noqa: BLE001 - collect them all
            broken[mid] = f"{type(err).__name__}: {err}"[:120]
    assert not broken


def test_imported_module_replaces_the_standin_in_module_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the first access, module globals and later `lazy()` calls hold the real module (no per-access hook)."""
    import types  # noqa: PLC0415

    holder = types.ModuleType("fastforks._lazy_rebind_probe")
    holder.colorsys = lazy("colorsys")
    monkeypatch.setitem(sys.modules, holder.__name__, holder)
    assert holder.colorsys.hls_to_rgb(0, 0, 0) == (0, 0, 0)
    import colorsys  # noqa: PLC0415

    assert holder.colorsys is colorsys
    assert lazy("colorsys") is colorsys
