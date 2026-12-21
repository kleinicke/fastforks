"""The kernels-vs-portable verdict of tools/mode_parity_device.py, on hand-made error rows (no model, no GPU)."""

from __future__ import annotations

import numpy as np
import pytest

mpd = pytest.importorskip("mode_parity_device")


def _f(rel_p99: float, cos: float, nonfinite: int = 0) -> dict:
    return {"kind": "float", "nonfinite": nonfinite, "rel_p99": rel_p99, "cos": cos}


def _leaf(ctl: dict, ker: dict, size: int = 100) -> dict:
    return {"size": size, "control": ctl, "kernels": ker}


def test_kernels_judged_against_the_control() -> None:
    # tapnext-pp on random weights: 70x the control's rel_p99 is a mismatch even though the cosine is fine
    assert mpd.verdict({".tracks": _leaf(_f(0.0038, 0.996), _f(0.27, 0.991))}) == "mismatch"
    # a noisy control (random weights) allows a noisy kernels path, up to the factor
    assert mpd.verdict({".x": _leaf(_f(0.05, 0.95), _f(0.12, 0.90))}) == "ok"
    # below the floors anything passes
    assert mpd.verdict({".x": _leaf(_f(1e-5, 1.0), _f(0.015, 0.995))}) == "ok"


def test_nonfinite_and_ints() -> None:
    assert mpd.verdict({".x": _leaf(_f(0.01, 0.99), _f(0.01, 0.99, nonfinite=3))}) == "mismatch"
    ints = {"kind": "int", "equal": 0.995}
    assert mpd.verdict({".labels": _leaf({"kind": "int", "equal": 1.0}, ints)}) == "ok"
    assert mpd.verdict({".labels": _leaf({"kind": "int", "equal": 1.0}, ints | {"equal": 0.5})}) == "mismatch"


def test_undecided_leaves() -> None:
    shape = {"kind": "shape"}
    assert mpd.verdict({".boxes": _leaf(shape, shape)}) == "inconclusive"
    assert mpd.verdict({".flag": _leaf(_f(0.0, 1.0), _f(0.9, 0.0), size=1)}) == "inconclusive"  # scalars skipped
    # control overflowed (no cosine), kernels within the floors: ok
    ctl = {"kind": "float", "nonfinite": 5, "rel_p99": float("nan")}
    assert mpd.verdict({".logits": _leaf(ctl, _f(0.01, 0.999, nonfinite=5))}) == "ok"


def test_error_row() -> None:
    ref = np.linspace(-1, 1, 1000, dtype=np.float32)
    row = mpd._error(ref, ref + 1e-4)
    assert row["kind"] == "float"
    assert row["nonfinite"] == 0
    assert row["rel_p99"] == pytest.approx(1e-4, rel=1e-2)
    assert row["cos"] == pytest.approx(1.0)
