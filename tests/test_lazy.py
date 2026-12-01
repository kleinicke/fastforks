"""The lazy module stand-in."""

from __future__ import annotations

import pytest

from fastforks._core.lazy import lazy


def test_missing_module_names_the_fix() -> None:
    """A stand-in whose module is not installed raises an ImportError that says what to do."""
    standin = lazy("fastforks_no_such_module")
    with pytest.raises(ImportError, match="not installed"):
        standin.anything  # noqa: B018
