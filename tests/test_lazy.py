"""The lazy module stand-in."""

from __future__ import annotations

import pytest

from fastforks._core.lazy import lazy


def test_missing_module_names_the_fix() -> None:
    """A stand-in whose module is not installed raises an ImportError that says what to do."""
    standin = lazy("fastforks_no_such_module")
    with pytest.raises(ImportError, match="not installed"):
        standin.anything  # noqa: B018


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
