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


def test_ratio_rule() -> None:
    assert mpd.t99(31) == pytest.approx(2.4528, abs=2e-3)
    assert mpd.t99(7) == pytest.approx(2.9980, abs=4e-3)
    rng = np.random.default_rng(0)
    old = rng.lognormal(0, 0.3, 32).tolist()
    noise = rng.lognormal(0, 0.3, 32)
    twice = [2 * x * k for x, k in zip(old, noise, strict=True)]
    mean, low, high, n = mpd.ratio(twice, old)
    assert low < mean < high
    assert mean == pytest.approx(2, rel=0.2)
    assert n == 32
    assert mpd.judge(twice, old, own=1.0)["verdict"] == "worse"
    assert mpd.judge(twice, old, own=100.0)["verdict"] == "not worse"  # 2 % of the model's own error
    assert mpd.judge(twice, old, own=None)["verdict"] == "farther"
    assert mpd.judge(old, twice, own=1.0)["verdict"] == "not worse"
    assert mpd.judge(old, old, own=1.0)["by"] == "ratio"
    assert mpd.judge(twice[:4], old[:4], own=1.0)["verdict"] == "open"  # too few inputs
    assert mpd.judge([0.0] * 32, old, own=1.0)["verdict"] == "not worse"


def test_noise_and_few_differences_stay_open() -> None:
    noisy = [4.0, 0.25] * 16
    assert mpd.judge(noisy, [1.0] * 32, own=1.0)["verdict"] == "open"  # 1x on average, but 1.5x is not excluded
    # inputs without any difference are left out: 27 of 32 equal clips do not hide the other five, nor prove a loss
    few, half = [0.0] * 27 + [2.0] * 5, [0.0] * 27 + [1.0] * 5
    assert mpd.ratio(few, half) is None
    assert mpd.judge(few, half, own=1.0)["verdict"] == "open"
    assert mpd.judge([1e-5] * 3 + [0.0] * 29, [0.0] * 32, None, share=True)["verdict"] == "not worse"


def test_a_small_distance_must_be_proved_too() -> None:
    old = [0.01 + 0.0001 * i for i in range(32)]
    even, jumpy = [2 * x for x in old], [0.0125] * 28 + [0.12] * 4  # both farther by a ratio, both below 3 % on average
    assert mpd.judge(even, old, own=1.0)["by"] == "distance"
    assert mpd.judge(jumpy, [0.005] * 32, own=1.0)["verdict"] == "open"
    assert mpd.judge([0.031] * 32, [0.01] * 32, own=1.0)["verdict"] == "worse"
    assert mpd.judge([0.0] * 7, [0.0] * 7, own=1.0)["verdict"] == "open"  # too few inputs


def test_the_cap_does_not_hide_garbage() -> None:
    """A few wild pixels: the capped distance is 1 % of the model's own error, the real one 10 times that error."""
    capped, raw = [0.01] * 32, [10.0] * 32
    assert mpd.judge(capped, [0.001] * 32, own=1.0, raw=raw)["verdict"] == "worse"


def test_model_verdict() -> None:
    def field(k: float, own: float | None, nonfinite: int = 0) -> dict:
        old = [1 + 0.01 * i for i in range(32)]
        return {"own": own, "nonfinite": nonfinite, "kernels": [k * x for x in old], "portable": old}

    row = {"ref": "m", "asked": 32, "images": 32, "fields": {"depth": field(1, 1), "points": field(3, 1)}}
    assert mpd.judge_row(row)[0] == "worse"
    assert mpd.judge_row(row, row)[0] == "not worse"  # against itself as the accepted state
    alone = row | {"references": {"dtype": "float32"}}  # portable is float32 itself here: no ratio
    assert mpd.judge_row(alone)[0] == "open"
    assert "ratio" not in mpd.judge_row(alone)[1]["points"]
    assert mpd.judge_row({"ref": "m", "fields": {"depth": field(1, 1, nonfinite=1)}})[0] == "worse"
    lines = mpd.table([row, {"ref": "x", "error": "OutOfMemoryError"}]).splitlines()
    assert lines[2].startswith("| x |")
    assert "| m | points |" in lines[3]
    assert len({line.count("|") for line in lines}) == 1


def test_more_inputs_for_the_undecided() -> None:
    noisy = {"own": None, "kernels": [4.0, 0.25] * 16, "portable": [1.0] * 32}
    row = {"ref": "m", "asked": 32, "images": 32, "fields": {"depth": noisy}}
    assert [mpd._done(row, n) for n in (32, 64)] == [True, False]
    assert mpd._done(row | {"images": 22}, 64)  # the data has no more
    assert mpd._done(row | {"fields": {"depth": noisy | {"kernels": [1.0] * 32}}}, 64)


def test_distances_of_instances() -> None:
    boxes = np.array([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 60, 60]], np.float32)
    want = {"boxes": boxes, "scores": np.array([0.9, 0.8, 0.4], np.float32), "labels": np.array([1, 2, 3])}
    # another order, one box 1 px off, and the weakest instance fell below the threshold
    got = {"boxes": boxes[[1, 0]] + [[1], [0]], "scores": np.array([0.7, 0.9], np.float32), "labels": np.array([2, 1])}
    d = mpd.distances(want, got, {})
    assert d["boxes"] == pytest.approx((0.5, 0.5, 0.5))
    assert d["scores"] == pytest.approx((0.1 / 3, 0.1 / 3, -0.1 / 3))
    other = mpd.distances(want, got | {"labels": np.array([5, 1])}, {})  # another class is another instance
    assert other["boxes"][0] == 0
    assert other["scores"][0] > d["scores"][0]


def test_distances_of_maps() -> None:
    x = np.linspace(0, 1, 100, dtype=np.float32)
    far = np.where(np.arange(100) == 0, 1e6, x)  # one pixel of sky: capped at the model's own error, and as it is
    assert mpd.distances({"depth": x}, {"depth": far}, {"depth": 0.5})["depth"] == pytest.approx((0.005, 1e4, 1e4))
    shifted = mpd.distances({"depth": x}, {"depth": x - 0.1}, {})["depth"]
    assert shifted == pytest.approx((0.1, 0.1, -0.1), rel=1e-4)  # the third is the bias
    labels = np.arange(100) % 7
    assert mpd.distances({"a": labels}, {"a": np.where(labels == 3, 0, labels)}, {}) == {"a": (0.14, 0.14, 0.0)}
    assert mpd.distances({"depth": x}, {"depth": x[:50]}, {}) == {"depth": None}
    tokens = mpd.distances({"token_ids": np.arange(10)}, {"token_ids": np.arange(8)}, {})
    assert tokens["token_ids"][0] == pytest.approx(0.2)
