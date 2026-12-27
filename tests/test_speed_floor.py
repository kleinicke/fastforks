"""The committed speed floor keeps its mode order: kernels <= portable <= the faster original, per ref and input.

Exceptions need an entry with the measured reason in docs/data/speed_allowlist.json; an entry that no longer matches a
violation fails too, so the list shrinks with each fix. Re-measuring against the floor needs a GPU:
`python tools/speed_check.py run --out rows.jsonl --check` (see CONTRIBUTING.md).
"""

import importlib
import json
from argparse import Namespace
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

import gen_docs
import merge_check
import speed_check
from fastforks._core import bench


def test_floor_mode_order_or_allowlisted():
    allow = json.loads(speed_check.ALLOW.read_text(encoding="utf-8"))
    found = dict(speed_check.static_violations())
    assert not sorted(set(found) - set(allow)), "slower than a mode it must not lose to; fix it or allowlist it"
    assert not sorted(set(allow) - set(found)), "stale allowlist entries: remove them"


def test_timing_starts_after_the_choice_of_a_cuda_graph():
    assert speed_check.WARMUP == bench.WARMUP


def test_allowlist_entries_give_a_reason():
    for key, reason in json.loads(speed_check.ALLOW.read_text(encoding="utf-8")).items():
        assert isinstance(reason, str), key
        assert len(reason) > 20, key


def test_startup_distinguishes_a_fresh_process_from_a_new_shape():
    later = {"mode": "kernels", "input": "1080x1920", "cold": True, "first_call_cold": False, "first_call_s": 0.2}
    first = later | {"input": "480x854", "first_call_cold": True, "first_call_s": 0.1}
    assert gen_docs._startup("flow", [later, first], [])["kernels"] == (first, "", "")
    assert gen_docs._startup("flow", [later], [])["kernels"] == (later, "", gen_docs._WARM)


def test_speed_floor_recognizes_task_organized_scene(tmp_path):
    scene = "Middlebury/MiddEval3/trainingH/Motorcycle/im0.png"
    flat = tmp_path / scene
    grouped = tmp_path / "stereo" / scene
    assert speed_check._scene_path(tmp_path, scene) == flat
    grouped.parent.mkdir(parents=True)
    grouped.touch()
    assert speed_check._scene_path(tmp_path, scene) == grouped
    flat.parent.mkdir(parents=True)
    flat.touch()
    assert speed_check._scene_path(tmp_path, scene) == flat


def test_tensorrt_rows_fail_on_all_nan_outputs():
    """A TensorRT engine that builds but outputs only NaN (mvsanywhere: a fused-graph TensorRT bug) is a failed row."""
    import torch  # noqa: PLC0415

    from fastforks._core.export import all_nan  # noqa: PLC0415 - speed_check's check

    nan = torch.full((2, 3), float("nan"))
    assert all_nan(nan) == "0"
    assert all_nan((torch.ones(2), nan)) == "1"
    assert all_nan({"depth": nan}) == "depth"
    assert all_nan((torch.ones(2), torch.tensor([float("nan"), 1.0]), torch.zeros(0))) is None
    assert all_nan(torch.zeros(3, dtype=torch.long)) is None


def test_only_takes_model_ids_and_rejects_unknown_names():
    """`--only` with a name that is no floor ref used to select nothing, so `run` ended without a row or an error."""
    ref = speed_check.floor_rows()[0]["ref"]
    assert speed_check._floor_refs([ref]) == {ref}
    assert speed_check._floor_refs(["mvsplat-re10k@1"]) == {"mvsplat-re10k"}
    with pytest.raises(SystemExit, match="no-such-model"):
        speed_check._floor_refs(["no-such-model"])


def test_supplemental_tracking_row_is_not_scheduled():
    """The fixed FP32 TensorRT comparison uses different arguments from the tracking speed worker."""
    jobs = speed_check.jobs(["cotracker3-online"])
    assert {j["mode"] for j in jobs} == {"portable", "kernels"}
    assert all(j["inputs"] for j in jobs)
    assert all(len(inp["label"].split("x")) == 2 for j in jobs for inp in j["inputs"])


def test_video_rows_are_not_timed_as_one_image():
    """`FxHxW` labels of single-view tasks (V-JEPA 2 64-frame rows) have their own harness; multi-view keeps them."""
    jobs = speed_check.jobs(["vjepa2-vitg-fpc64-256", "pi3"])
    labels = {(j["ref"], inp["label"]) for j in jobs for inp in j["inputs"]}
    assert ("pi3", "8x336x518") in labels
    assert not any(ref.startswith("vjepa2") and label.count("x") == 2 for ref, label in labels)


def test_edges_compile_and_tensorrt_use_the_task_standard_input():
    jobs = speed_check.jobs(["hed"], modes=("compile", "tensorrt"))
    assert {j["mode"] for j in jobs} == {"compile", "tensorrt"}
    assert all([inp["label"] for inp in j["inputs"]] == ["1080x1920"] for j in jobs)


@pytest.mark.parametrize(
    ("family", "label", "shape"),
    [("memfof", "375x1242", (1, 375, 1242)), ("sea_raft", "1080x1920", (1, 1080, 1920))],
)
def test_flow_export_uses_source_geometry(family, label, shape):
    """An optical-flow export performs the runner's resize itself."""
    model = Namespace(card=Namespace(family=family))

    def capture_runner_input():
        pytest.fail("runner input shape has already been transformed")

    assert speed_check._net_input(model, "flow", capture_runner_input, label) == shape


def test_timing_export_preserves_clip_scope(tmp_path, capsys):
    """Keep the job key and measured clip shape available to downstream report generation."""
    frames = Namespace(shape=(8, 3, 256, 256))
    queries = Namespace(shape=(16, 3))
    row = {
        "side": "lib",
        "ref": "model",
        "task": "tracking",
        "mode": "tensorrt",
        "input": "256x256",
        "ms": 20,
        **speed_check._sequence_scope("tracking", (frames, queries), exported=True),
    }
    rows = tmp_path / "timings.jsonl"
    rows.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert speed_check.export(rows, "test", "test") == 0
    published = json.loads(capsys.readouterr().out)
    assert published["input"] == "256x256"
    assert published["comparison_input"] == "8x256x256"
    assert (published["frames"], published["queries"]) == (8, 16)
    assert published["backend_part"] == "8 frames with 16 queries"


def test_merge_runs_goldens_for_modes_without_speed_rows(monkeypatch, tmp_path):
    floor = tmp_path / "speed.jsonl"
    floor.write_text(
        json.dumps({"ref": "measured", "mode": "portable", "task": "depth", "input": "480x640"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(speed_check, "FLOOR", floor)
    sel = {"families": {"demo": {"task": "depth", "refs": ["measured@1", "fresh@1", "fresh@2"]}}}
    jobs = merge_check.jobs(sel, [], ["portable", "kernels"])
    assert {(j["ref"], j["mode"], bool(j["inputs"])) for j in jobs} == {
        ("measured", "portable", True),
        ("measured@1", "kernels", False),
        ("fresh@1", "portable", False),
        ("fresh@1", "kernels", False),
        ("fresh@2", "portable", False),
        ("fresh@2", "kernels", False),
    }


def test_full_measurement_prepares_input_without_core_capture(monkeypatch, tmp_path):
    """Interactive sessions have no safely replayable runner call, but still get a full speed measurement."""
    import torch  # noqa: PLC0415

    calls, rows = [], []

    def full(*, prepare=False):
        calls.append("prepare" if prepare else "call")

    monkeypatch.setattr(speed_check, "measure", lambda fn: (fn(), {"ms": 1.0})[1])
    monkeypatch.setattr(speed_check, "_append", lambda _out, row: rows.append(row.copy()))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    spec = {
        "task": "volume",
        "side": "lib",
        "mode": "compile",
        "inputs": [{"label": "200x200", "scene": ""}],
        "no_profile": True,
    }
    speed_check.speed_step(None, spec, {}, [("200x200", full, None)], tmp_path / "rows.jsonl")
    assert calls == ["prepare", "call"]
    assert rows[0]["ms"] == 1.0
    assert "core_ms" not in rows[0]
    assert "fails" not in rows[0]


def test_full_timing_can_skip_runner_replay(monkeypatch, tmp_path):
    """The full-call timing is recorded and its inputs released without a runner replay."""
    import torch  # noqa: PLC0415

    calls, rows = [], []

    def full(*, prepare=False):
        calls.append("prepare" if prepare else "call")

    def core(*, release=False):
        assert release
        calls.append("release")

    monkeypatch.setattr(speed_check, "measure", lambda fn: (fn(), {"ms": 1.0, "peak_alloc_mb": 2})[1])
    monkeypatch.setattr(speed_check, "_append", lambda _out, row: rows.append(row.copy()))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    spec = {
        "task": "multiview",
        "side": "lib",
        "mode": "portable",
        "inputs": [{"label": "480x640", "scene": ""}],
        "no_profile": True,
        "no_core": True,
    }
    speed_check.speed_step(None, spec, {}, [("480x640", full, core)], tmp_path / "rows.jsonl")
    assert calls == ["prepare", "call", "release"]
    assert (rows[0]["ms"], rows[0]["peak_alloc_mb"]) == (1.0, 2)
    assert rows[0]["core_skipped"]
    assert "core_ms" not in rows[0]


def test_direct_concept_capture_keeps_public_input_and_threshold():
    """SAM 3 can process a fresh prompt without calling embed on the runner proxy."""
    import torch  # noqa: PLC0415

    class Runner:
        def image_concepts(self, image, text, boxes, labels, *, threshold):
            return image.shape, text, boxes, labels, threshold

    runner = Runner()
    model = SimpleNamespace(card=SimpleNamespace(family="sam3"), _runner=runner)
    image = torch.zeros(1, 3, 32, 48)

    def call():
        return model._runner.image_concepts(image, "object", None, None, threshold=0.4)

    assert speed_check._net_input(model, "promptable_segmentation", call, "32x48") == (1, 32, 48)
    assert model._runner is runner
    model._runner = speed_check._Capture(runner)
    expected = call()
    fn, args, kwargs = model._runner.__dict__["_args"]
    assert fn(*args, **kwargs) == expected


def test_restoration_core_capture_preserves_runner_postprocessing():
    """Record a runner-only replay without replacing the public output transform."""

    class Runner:
        def __call__(self, image):
            return {"image": image * 2}

        def run_with_post(self, image, post):
            return post(self(image)["image"])

    capture = speed_check._Capture(Runner())
    assert isinstance(capture, Runner)  # the task's isinstance checks (mesh results: `runner.faces`) see the runner
    assert capture.run_with_post(3, lambda image: image + 1) == 7
    assert capture.run_with_post(5, lambda image: image + 1) == 11
    runner, args, kwargs = capture.__dict__["_args"]
    assert runner(*args, **kwargs) == {"image": 6}


def test_core_timing_uses_its_own_input_size(monkeypatch):
    """Recording the first size's runner must neither measure nor warm the last size."""
    import torch  # noqa: PLC0415

    built, ran = [], []

    class Model:
        backend = SimpleNamespace(mode="kernels", dtype="float16", kernels=())

        def __init__(self):
            self._runner = lambda label: ran.append(label) or label

        def __call__(self, label):
            return self._runner(label)

    def inputs(_model, _task, _ref, value):
        built.append(value["label"])
        return (value["label"],), {}

    task = SimpleNamespace(load=lambda *_args, **_kwargs: Model())
    monkeypatch.setattr(speed_check, "importlib", SimpleNamespace(import_module=lambda _name: task))
    monkeypatch.setattr(speed_check, "lib_inputs", inputs)
    monkeypatch.setattr(speed_check, "_read_weights", lambda *_args: None)
    monkeypatch.setattr(speed_check, "_sync", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    spec = {
        "task": "interpolation",
        "mode": "kernels",
        "ref": "example",
        "inputs": [
            {"label": "480x854"},
            {"label": "1080x1920"},
        ],
    }
    _, [(_, _, small_core), (_, _, large_core)] = speed_check._lib_job(spec)

    assert small_core() == "480x854"
    assert built == ["480x854"]
    assert ran == ["480x854", "480x854"]  # public recording, then direct runner timing
    assert large_core() == "1080x1920"
    assert built == ["480x854", "1080x1920"]
    assert ran[-2:] == ["1080x1920", "1080x1920"]


def test_resume_distinguishes_full_timing_and_runner_timing(monkeypatch):
    """A timing receipt without the optional runner result can only resume the same timing scope."""
    monkeypatch.setattr(speed_check, "files_hash", lambda _: "hash")
    job = {"ref": "model", "mode": "portable", "inputs": [{"label": "32x32"}]}
    row = {"side": "lib", "ref": "model", "mode": "portable", "input": "32x32", "code_hash": "hash"}
    fast = job | {"no_core": True}
    skipped = row | {"core_skipped": True}
    assert speed_check._done([skipped], "lib", fast)
    assert not speed_check._done([skipped], "lib", job)
    assert speed_check._done([row], "lib", fast)
    assert speed_check._done([row], "lib", job)


def test_interrupted_merge_worker_invalidates_previous_pass(monkeypatch, tmp_path):
    """A worker killed after writing a timing needs a fresh golden on the next run."""
    ref, mode = "demo", "portable"
    out = tmp_path / "rows.jsonl"
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"families": {"demo": {"task": "depth", "refs": [ref + "@1"]}}}), encoding="utf-8")
    floor = tmp_path / "speed.jsonl"
    floor.write_text(
        json.dumps({"ref": ref, "mode": mode, "task": "depth", "input": "32x32", "ms": 1.0}) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(merge_check, "speed_check", lambda: speed_check)
    monkeypatch.setattr(speed_check, "FLOOR", floor)
    monkeypatch.setattr(speed_check, "files_hash", lambda _: "hash")
    monkeypatch.setattr(speed_check, "_commit", lambda: "revision")
    base = {"side": "lib", "ref": ref, "mode": mode, "task": "depth", "code_hash": "hash"}
    timing = base | {"input": "32x32", "ms": 1.0, "peak_alloc_mb": 10, "peak_reserved_mb": 20}
    golden = base | {"input": "golden", "golden": "pass", "golden_mean": 0.0, "golden_p99": 0.0}
    speed_check._append(out, timing)
    speed_check._append(out, golden)

    def interrupted(cmd, **_kwargs):
        speed_check._append(out, timing)
        return CompletedProcess(cmd, returncode=124)

    monkeypatch.setattr(merge_check.subprocess, "run", interrupted)
    args = Namespace(
        selection=selection,
        out=out,
        family=[],
        modes=[mode],
        golden_only=False,
        no_core=True,
        profile=False,
        force=True,
        prefix="",
        batch_size=1,
    )
    assert merge_check.run(args) == 1
    rows = speed_check.read_rows(out)
    assert rows[-1]["error"] == "worker rc=124"
    (job,) = merge_check.jobs(json.loads(selection.read_text(encoding="utf-8")), [], [mode])
    assert merge_check._done(speed_check, rows[:2], job)
    assert not merge_check._done(speed_check, rows, job)
    assert merge_check._done(speed_check, [*rows, golden], job)


def test_grouped_goldens_retry_only_unfinished_jobs(monkeypatch, tmp_path):
    """A failed group keeps its passing checks and isolates the unfinished checks."""
    out = tmp_path / "rows.jsonl"
    selection = tmp_path / "selection.json"
    refs = ["a@1", "b@1", "c@1"]
    selection.write_text(json.dumps({"families": {"demo": {"task": "depth", "refs": refs}}}), encoding="utf-8")
    monkeypatch.setattr(merge_check, "speed_check", lambda: speed_check)
    monkeypatch.setattr(speed_check, "files_hash", lambda _: "hash")
    monkeypatch.setattr(speed_check, "_commit", lambda: "revision")
    monkeypatch.setattr(
        merge_check, "_golden_sources_by_ref", lambda jobs, _commit: {j["ref"]: ("scope",) for j in jobs}
    )
    attempts = []

    def record(spec, verdict):
        row = {k: spec[k] for k in ("side", "ref", "mode", "task", "golden_source")}
        speed_check._append(
            out,
            row | {"input": "golden", "golden": verdict, "code_hash": "hash", "golden_mean": 0.0, "golden_p99": 0.0},
        )

    def run(cmd, **_kwargs):
        specs = json.loads(cmd[-1])
        if isinstance(specs, list):
            attempts.append(tuple(s["ref"] for s in specs))
            record(specs[0], "pass")
            record(specs[1], "fail")
            return CompletedProcess(cmd, returncode=1)
        attempts.append((specs["ref"],))
        record(specs, "pass")
        return CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(merge_check.subprocess, "run", run)
    args = Namespace(
        selection=selection,
        out=out,
        family=[],
        modes=["portable"],
        golden_only=True,
        no_core=True,
        profile=False,
        force=False,
        prefix="",
        batch_size=3,
    )
    assert merge_check.run(args) == 0
    assert attempts == [tuple(refs), ("b@1",), ("c@1",)]
    assert merge_check.run(args) == 0
    assert len(attempts) == 3


def test_grouped_worker_stops_before_a_failed_golden_affects_other_jobs(monkeypatch, tmp_path):
    import torch  # noqa: PLC0415

    out = tmp_path / "rows.jsonl"
    attempts = []

    def worker(spec):
        attempts.append((spec["ref"], spec["warm_worker"]))
        verdict = "pass" if len(attempts) == 1 else "fail"
        speed_check._append(out, {"input": "golden", "golden": verdict})
        return 0

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(merge_check, "worker", worker)
    specs = [{"ref": ref, "out": str(out)} for ref in ("first", "second", "third")]
    assert merge_check.worker_batch(specs) == 1
    assert attempts == [("first", False), ("second", True)]


def test_check_flags_a_dtype_change_against_the_floor(monkeypatch, tmp_path, capsys):
    floor = {"ref": "m", "mode": "portable", "input": "1x1", "ms": 10.0, "backend": {"dtype": "float16"}}
    row = floor | {"side": "lib", "backend": {"dtype": "float32"}}
    monkeypatch.setattr(speed_check, "floor_rows", lambda: [floor])
    monkeypatch.setattr(speed_check, "read_rows", lambda _p: [row])
    assert speed_check.check(tmp_path / "rows.jsonl") == 1
    assert "dtype float32 != floor float16" in capsys.readouterr().out


def test_portable_floor_rows_use_the_cards_default_dtype():
    """The headline portable row is the dtype a user gets on CUDA (card `cuda_dtype`), same as kernels/original rows."""
    bad = []
    for (ref, mode, inp), r in speed_check._floor_index().items():
        got = (r.get("backend") or {}).get("dtype")
        if mode != "portable" or not got:
            continue
        want = str(importlib.import_module(f"fastforks.{r['task']}").model_card(ref).portable_cuda_dtype)
        if got.removeprefix("torch.") != want:
            bad.append((ref, inp, got, want))
    assert not bad, bad


def test_detection_reference_keeps_byte_pixels(monkeypatch: pytest.MonkeyPatch):
    import torch  # noqa: PLC0415

    import _original  # noqa: PLC0415
    from fastforks.detection import _api  # noqa: PLC0415

    image = torch.tensor([[[0, 1]], [[2, 128]], [[254, 255]]], dtype=torch.uint8)
    monkeypatch.setattr(_api, "bench_inputs", lambda _model, _size: ((image,), {}))
    for family in ("deepforest", "table_transformer", "dfine"):
        [(_, _, (rgb,))] = _original.LOCAL[family].inputs("unused")
        assert rgb.dtype == torch.uint8
        assert torch.equal(rgb, image)


def test_multiview_reference_uses_the_same_unrounded_images_and_calibration():
    import torch  # noqa: PLC0415

    import speed_original  # noqa: PLC0415
    from fastforks._core.bench import BenchSize  # noqa: PLC0415
    from fastforks.multiview._api import bench_inputs  # noqa: PLC0415

    runner = Namespace(
        min_views=2, max_views=None, intrinsics="required", cam_to_world="required", depth_range="required"
    )
    model = Namespace(_runner=runner, _device=torch.device("cpu"))
    (images,), kw = bench_inputs(model, BenchSize(512, 640, 8))  # ty: ignore[invalid-argument-type]
    [(label, _, (rgb, k, poses, bounds))] = speed_original._multiview_inputs("cpu")
    assert label == speed_check.STANDARD["multiview"] == "8x512x640"
    assert rgb.shape == (8, 3, 512, 640)
    assert torch.equal(rgb, images)
    assert torch.equal(k, kw["intrinsics"])
    assert torch.equal(poses, kw["cam_to_world"])
    assert tuple(bounds.tolist()) == kw["depth_range"]


def test_resplat_reference_respects_dataset_bounds(monkeypatch):
    """DTU overrides the checkpoint bounds for every view. Synthetic speed runs retain the defaults."""
    import torch  # noqa: PLC0415

    import _original  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    class Encoder:
        def cuda(self):
            return self

        def __call__(self, ctx, global_step):
            assert global_step == 0
            return {"depths": [ctx["near"][0, :, None, None]], "condition_features": None, "gaussians": None}

        def forward_update(self, ctx, *_):
            bounds.append((ctx["near"].tolist(), ctx["far"].tolist()))

    bounds = []
    views = 8

    def context(*_):
        return {"near": torch.full((1, views), 0.5), "far": torch.full((1, views), 100.0)}, None, None

    recipe = SimpleNamespace(
        network=lambda *_args, **_kw: Encoder(),
        NativeRenderer=object,
        REF_COMMIT="test",
        TRAIN_LONG_SIDE={"resplat-base-re10k": 256},
        context=context,
        scene_scale=lambda _: 1.0,
    )
    monkeypatch.setattr(_original, "_golden", lambda _: recipe)
    monkeypatch.setattr(registry, "weights", lambda *_args, **_kw: ["unused"])
    monkeypatch.setenv("FF_RESPLAT_REPO", ".")
    call = _original._resplat(SimpleNamespace(), "resplat-base-re10k@1", fp16=False)
    images = torch.zeros(views, 3, 5, 7)
    call(images, None, None)
    call(images, None, None, torch.tensor([425.0, 935.0]))
    assert bounds == [([[0.5] * views], [[100.0] * views]), ([[425.0] * views], [[935.0] * views])]


def test_multiview_benchmark_uses_explicit_view_count(monkeypatch):
    def fake_inputs(_model, size):
        return (Namespace(shape=(size.views, 3, size.height, size.width)),), {}

    monkeypatch.setattr(bench, "bench_inputs", fake_inputs)
    args, _ = speed_check.lib_inputs(None, "multiview", "pi3x", {"label": "4x336x518", "scene": "synthetic"})
    assert args[0].shape == (4, 3, 336, 518)
    assert speed_check._sequence_scope("multiview", args) == {"views": 4}

    for label, expected in (("1536x1024", (5, 3, 1024, 1536)), ("8x512x640", (8, 3, 512, 640))):
        args, _ = speed_check.lib_inputs(None, "multiview", "patchmatchnet", {"label": label, "scene": "synthetic"})
        assert args[0].shape == expected


def test_multiview_backend_input_and_export(monkeypatch, tmp_path, capsys):
    base = {"ref": "pi3x", "task": "multiview", "mode": "portable", "scene": "synthetic"}
    rows = [base | {"input": size} for size in ("1080x1920", "8x512x640")]
    monkeypatch.setattr(speed_check, "floor_rows", lambda: rows)
    jobs = speed_check.jobs(["pi3x"], modes=("compile", "tensorrt"))
    assert [job["inputs"][0]["label"] for job in jobs] == ["8x512x640"] * 2
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(rows[1] | {"side": "lib", "ms": 10, "views": 8}) + "\n", encoding="utf-8")
    speed_check.export(path, "measurement.jsonl", "measure")
    assert json.loads(capsys.readouterr().out)["views"] == 8


def test_sam31_reference_loads_the_native_detector_before_timing(monkeypatch, tmp_path):
    import _original  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    checkpoint = tmp_path / "multiplex.pt"
    used = []
    adapter = SimpleNamespace(model=object(), build=lambda ref, fp16: (ref, fp16))
    monkeypatch.setattr(_original, "bench", lambda: SimpleNamespace(FAM={"sam3": adapter}))
    monkeypatch.setattr(registry, "weights", lambda _card, variant: [checkpoint] if variant.id == "sam3.1" else [])
    recipe = SimpleNamespace(native_detector=lambda model, path: used.append((model, path)))
    monkeypatch.setattr(_original, "_golden", lambda _name: recipe)
    assert _original._SPECIAL["sam3.1"]("sam3.1@1", fp16=False) == ("sam3.1@1", False)
    assert used == [(adapter.model, checkpoint)]
    assert "sam3" not in _original._SPECIAL
