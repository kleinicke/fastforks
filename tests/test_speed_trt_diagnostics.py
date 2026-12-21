"""TensorRT speed rows must retain numerical diagnostics for every output."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

import speed_check
from fastforks._core import bench, export
from speed_check import trt_output_diagnostics


def test_trt_diagnostics(monkeypatch):
    monkeypatch.setattr(export, "output_names", lambda _model, _module, out: list(out))

    class Model:
        def module(self):
            return lambda x: {"value": x, "indices": torch.tensor([1, 2])}

    model = Model()
    x = torch.tensor([1.0, 2.0])
    actual = {"value": torch.tensor([1.5, 2.0]), "indices": torch.tensor([1, 3])}
    out = trt_output_diagnostics(model, (x,), actual)
    assert out["outputs"]["value"]["max_abs"] == 0.5
    assert out["outputs"]["indices"]["unequal"] == 1
    with pytest.raises(ValueError, match="nonfinite"):
        trt_output_diagnostics(model, (x,), {**actual, "value": torch.tensor([float("nan"), 2.0])})
    with pytest.raises(ValueError, match="names"):
        trt_output_diagnostics(model, (x,), {"wrong": x})


def test_trt_releases_eager_before_build_and_counts_engine_once(tmp_path, monkeypatch):
    class Eager:
        def module(self):
            return lambda x: {"out": x + 1}

        def example_inputs(self, h, w, batch):
            return (torch.ones(batch, 3, h, w),)

        def export_onnx(self, path, *_args, **_kwargs):
            return path

    class Engine:
        def __init__(self, _path):
            pass

        def run(self, x):
            return {"out": x + 1}

        def __call__(self, x):
            return self.run(x)

    model = Eager()
    calls = [("3x4", model.module, None)]

    def build(_onnx, path):
        assert (_onnx.parent / "reference.pt").exists()
        path.touch()
        return path

    def measure(call):
        assert call()["out"].shape == (1, 3, 3, 4)
        return {"peak_alloc_mb": 10, "peak_reserved_mb": 30, "peak_first_alloc_mb": 9, "peak_first_reserved_mb": 18}

    monkeypatch.setattr(export, "output_names", lambda _model, _module, result: list(result))
    monkeypatch.setattr(export, "build_tensorrt", build)
    monkeypatch.setattr(export, "TensorRTEngine", Engine)
    monkeypatch.setattr(speed_check, "measure", measure)
    monkeypatch.setattr(speed_check, "_net_input", lambda *_args: (1, 3, 4))
    monkeypatch.setattr(speed_check, "_sync", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 5 << 20)
    # Free device memory falls by 120 MiB. The PyTorch pool accounts for 20 of those.
    free, reserved = iter([1000, 880]), iter([10, 30])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(free) << 20, 2000 << 20))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: next(reserved) << 20)
    out = tmp_path / "engine.jsonl"
    spec = {"task": "depth", "mode": "tensorrt", "inputs": [{"label": "3x4"}]}
    spec.update(out=str(out), trt_dir=str(tmp_path), save_engines=str(tmp_path / "saved"))
    speed_check.trt_step(model, spec, {}, calls, out)
    assert not out.exists()
    load = torch.load
    monkeypatch.setattr(torch, "load", lambda path, **_kw: load(path, map_location="cpu", weights_only=True))
    speed_check._trt_engine(spec)
    row = json.loads(out.read_text())
    assert row["numeric_check"]["outputs"]["out"]["max_abs"] == 0
    assert row["engine_sha256"] == hashlib.sha256(b"").hexdigest()
    assert (tmp_path / "saved" / f"{row['engine_sha256']}.engine").is_file()
    assert row["pre_engine_alloc_mb"] == 5
    assert row["device_mb"] == 100
    assert row["peak_alloc_mb"] == 110
    assert row["peak_reserved_mb"] == 130
    assert row["peak_first_alloc_mb"] == 109
    assert row["peak_first_reserved_mb"] == 118
    assert row["torch_peak_reserved_mb"] == 30


@pytest.mark.parametrize("succeed", [True, False])
def test_trt_export_and_timing_use_separate_workers(monkeypatch, *, succeed: bool):
    calls = []

    def run(cmd, *, env, timeout, check):
        stage = json.loads(cmd[-1])
        assert cmd[:-1] == ["lock", "python", "worker"]
        assert 0 < timeout <= 50
        calls.append(stage)
        if succeed:
            (Path(stage["trt_dir"]) / "job.json").touch()
        return speed_check.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(speed_check.subprocess, "run", run)
    spec = {"mode": "tensorrt", "side": "lib"}
    assert speed_check._run_worker(spec, ["lock", "python", "worker", json.dumps(spec)], {}, 50) == 0
    assert len(calls) == 1 + int(succeed)
    assert "trt_engine" not in calls[0]
    assert not Path(calls[0]["trt_dir"]).exists()
    if succeed:
        assert calls[1] == calls[0] | {"trt_engine": True}


def test_tracking_export_uses_the_benchmark_video_and_queries(tmp_path, monkeypatch):
    video = torch.rand(24, 3, 5, 6)
    queries = torch.rand(256, 3)
    spec = {"task": "tracking", "inputs": [{"label": "5x6"}], "trt_dir": str(tmp_path)}
    exported = []

    def save(model, path, height, width, *, inputs):
        assert (height, width) == (5, 6)
        exported.append(inputs)
        path.touch()

    monkeypatch.setattr(bench, "bench_inputs", lambda *_args: ((video, queries), {}))
    monkeypatch.setattr(export, "export_onnx", save)
    monkeypatch.setattr(speed_check, "_net_input", lambda *_args: (1, 5, 6))
    monkeypatch.setattr(speed_check, "_trt_reference", lambda _model, args: {"video": args[0]})
    speed_check.trt_step(object(), spec, {}, [("5x6", None, None)], tmp_path / "out.jsonl")

    assert len(exported) == 1
    assert exported[0][0] is video
    assert exported[0][1] is queries
    row = json.loads((tmp_path / "job.json").read_text())
    assert (row["frames"], row["queries"]) == (24, 256)
    assert row["backend_part"] == "24 frames with 256 queries"
    assert row["input"] == "5x6"
    assert "comparison_input" not in row
    torch.testing.assert_close(torch.load(tmp_path / "inputs.pt", weights_only=True), (video, queries))


def test_save_engine_reuses_identical_content_and_preserves_a_conflict(tmp_path):
    source = tmp_path / "model.engine"
    source.write_bytes(b"test plan")
    dest = tmp_path / "plans"
    digest = speed_check._save_engine(source, dest)
    assert speed_check._save_engine(source, dest) == digest
    target = dest / f"{digest}.engine"
    assert target.read_bytes() == source.read_bytes()
    target.write_bytes(b"other content")
    with pytest.raises(ValueError, match="digest mismatch"):
        speed_check._save_engine(source, dest)
    assert target.read_bytes() == b"other content"
