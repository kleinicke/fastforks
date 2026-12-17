"""Regression checks for the device graph profiling CLI."""

import importlib
import json
from pathlib import Path

import pytest
import torch

from fastforks._core import linux_graph_defaults as defaults
from fastforks._core import registry


@pytest.fixture
def profiler(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    before = defaults.allows
    tool = importlib.import_module("graph_profile_device")
    assert defaults.allows is before
    return tool


def test_reprofiling_overrides_existing_admission_only_during_trial(profiler, monkeypatch):
    key, profiles = next(iter(defaults.APPROVED.items()))
    approved = defaults.APPROVED

    def admits(_model, _call):
        return profiles[0] in defaults.APPROVED.get(key, ())

    monkeypatch.setattr(defaults, "allows", admits)
    monkeypatch.setattr(profiler, "_measure", lambda *_: {"ran": defaults.allows(None, None)})
    eager = profiler._side("model", 1, 1, "bench", None)
    assert not eager["ran"]
    assert not eager["admitted"]
    trial = profiler._Admit()
    replay = profiler._side("model", 1, 1, "bench", trial)
    assert replay["ran"]
    assert replay["admitted"]
    assert trial.asked == [key]
    assert defaults.allows is admits
    assert defaults.APPROVED is approved


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (torch.tensor([2**25]), torch.tensor([2**25 + 1])),
        (torch.tensor([1]), torch.tensor([1.0])),
        (torch.tensor([float("nan")]), torch.tensor([float("nan")])),
        ({}, {}),
    ],
)
def test_inexact_or_unchecked_outputs_cannot_claim_parity(profiler, a, b):
    identical, _ = profiler._diff(profiler._leaves(a), profiler._leaves(b))
    assert not identical


def test_emitter_requires_an_eager_baseline_and_actual_replay(profiler, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(profiler, "_build_ids", dict)
    monkeypatch.setattr(profiler, "_card_libs", dict)
    row = {
        "ref": "sample",
        "input": "1x1",
        "date": "2026-12-17",
        "identical": True,
        "max_abs_diff": 0.0,
        "runtime": ["test"],
        "resources": [[], []],
        "eager": {"admitted": False, "ms": 10.0, "peak_reserved_mb": 100},
        "graph": {"admitted": True, "ms": 5.0, "peak_reserved_mb": 110, "graphs_held": 1, "replays": 2},
    }
    rows = [
        dict(row, keys=["valid"]),
        dict(row, keys=["invalid_baseline"], eager=dict(row["eager"], admitted=True)),
        dict(row, keys=["invalid_replay"], graph=dict(row["graph"], replays=0)),
        dict(row, keys=["invalid_override"], layout="numpy", identical=False),
    ]
    data = tmp_path / "test.jsonl"
    data.write_text("\n".join(map(json.dumps, rows)))
    profiler.emit(str(data), "test", frozenset({"sample@1x1"}))
    result = capsys.readouterr().out
    assert "valid: _profiles" in result
    assert "invalid" not in result


def test_stale_check_reads_the_card_libraries_of_the_measured_target(profiler):
    card = registry.cards("classification")["mobilenet_v2.tv2_in1k"][0]
    assert "torch_resize" in card.kernel_libs  # limited to linux:sm_120 by `kernel_targets`
    orin = {"ref": "mobilenet_v2.tv2_in1k", "resources": [["cudnn_hacc@cudnn90300", "fvm_conv@aaa:sm_87"], []]}
    desktop = {"ref": orin["ref"], "resources": [["fvm_conv@aaa:sm_120"], []]}
    libs = {orin["ref"]: card}
    assert profiler._stale(orin, {}, libs) == ["+fvm_extra", "+fvm_mb", "+fvm_r3"]
    assert "+torch_resize" in profiler._stale(desktop, {}, libs)
