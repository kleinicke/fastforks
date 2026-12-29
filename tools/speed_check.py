"""Speed + memory regression check of the portable / kernels modes against the committed floor (docs/data/speed.jsonl).

    python tools/speed_check.py list [--only REF ...]                 # jobs = the floor's (ref, mode) with their inputs
    python tools/speed_check.py run --out rows.jsonl [--only REF ...] [--changed-since COMMIT] [--modes kernels]
        [--prefix "timeout 300"] [--forks plugin.py] [--check]
    python tools/speed_check.py check rows.jsonl                      # rows vs the floor: exit 1 on a regression
    python tools/speed_check.py static                                 # no GPU: mode ordering of the floor rows
    python tools/speed_check.py report rows.jsonl                      # library vs `--forks` side, markdown
    python tools/speed_check.py export rows.jsonl --source FILE        # library rows as floor rows (stdout)
    python tools/speed_check.py run --trace-diff --out trace.jsonl --forks plugin.py; ... trace-diff trace.jsonl

`run` measures one (ref, mode) per subprocess (a timeout or crash becomes an error row), appends JSON rows to `--out`.
Protocol per input (smallest first, same inputs as the floor rows: real KITTI / Middlebury images where the floor names
them, else the task's synthetic `bench_inputs`; their build's cached memory released): first call, 15 warm-up calls
(3 when they take over 5 s), then 3 rounds of 5 timed calls (CUDA-synchronised); `ms` = median of the
round medians, `noise` = (max - min) /
median of the round medians, peaks = max over all calls. Each (ref, side, mode) runs in a fresh
process (`cold`): `torch_import_s`, `cuda_init_s`, `import_s` (the fastforks task module), `load_s` (the load call until
the model is on the GPU; fork side: the fork's own imports included), per input `first_call_s` and its peak
(`peak_first_*_mb`; `first_call_cold` on the job's first input, later inputs are a new shape in the warm process). Each
row also records the task runner's time on the tensors the full call passed it (`core_ms`, when captured) and a short
profile of the full call on one input per task (CUDA time share of layout copies / casts, other elementwise kernels,
host syncs per call, top kernels). `export` turns the library rows into floor rows (the fields of
docs/data/speed.jsonl).

`run --modes compile tensorrt --out docs/data/speed_compile.jsonl` measures, per ref of the floor's portable rows at the
task's standard input (`STANDARD`, else its smallest), `model.compile()` on portable (`compile`: a fresh process
with empty Inductor / Triton caches, so `first_call_s` = `compile_s` is the cold compile; warm `ms`, peaks as above) and
the fp16 TensorRT engine of the portable model (`tensorrt`: `onnx_export_s`, `engine_build_s`, warm `ms` of
`TensorRTEngine` on synthetic inputs of the timed call's network input shape, `device_mb` = device memory the engine
holds after loading and running it). The export worker exits before a second worker builds and times the engine.
The first-call and warmed peaks add the engine's resident memory to the PyTorch peaks, excluding the exporting
model and avoiding double counting the PyTorch pool. The workers share the timeout and a temporary directory
with the ONNX graph, example inputs and eager outputs. Use --force to remeasure older rows for the same model.
A failure (error, build failure, timeout) becomes a row with
`fails: <short reason>`, not a crash.

Rows are keyed by (ref, mode, input, code hash): the hash covers the fastforks source files the job imported, the
kernel ids of its backend and the torch version, so a later `run` skips jobs whose files did not change;
`--changed-since` runs only jobs whose recorded files changed since that commit (both read the earlier rows of
`--out`). `--check` (or `check`) fails when a row is slower than floor x (1 + max(5 %, its noise band)) or its peak
allocated / reserved MB exceeds the floor by more than 5 % (and 8 MB).

`run --trace-diff` writes, per (ref, side, mode) on the task's profile input, the warm wall time, the summed CUDA
kernel time, their gap (launch / CPU overhead) and the kernel time per group (kernel family; launching op); the
`trace-diff` command lists, per model, the groups where the library spends more than the fork (> 10 % and > 0.05 ms
per call), also when the library is faster in total (a regression masked by another gain).

`--forks` names a plugin file (outside the package) that adds a reference side, e.g. the pre-library fork of a model:
`FORKS[(ref, mode)] = {"python": ..., "env": {...}, "key": ...}` and `fork_job(spec, task, labels) -> (info, [(label,
call)])`, run in that python. Side order alternates per job. `static` checks, per ref and input of the floor, that
kernels is not slower than portable and neither is slower than the faster original (`upstream` / `upstream-default`)
by more than 3 %; known exceptions with their measured reason are in docs/data/speed_allowlist.json.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import itertools
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from _data import DATA

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def _scene_path(root: Path, relative: str) -> Path:
    """Resolve a speed-floor image in flat and task-organized data roots."""
    direct = root / relative
    if direct.is_file():
        return direct
    grouped = root / "stereo" / relative
    return grouped if grouped.is_file() else direct


ROOT = Path(__file__).resolve().parents[1]
FLOOR = ROOT / "docs" / "data" / "speed.jsonl"
ALLOW = ROOT / "docs" / "data" / "speed_allowlist.json"
MODES = ("portable", "kernels")
NEW_MODES = ("compile", "tensorrt")  # portable + `model.compile()`; the fp16 TensorRT engine of portable
COMPILE_DATA = ROOT / "docs" / "data" / "speed_compile.jsonl"
WARMUP, RUNS, ROUNDS = 15, 5, 3  # as fastforks._core.bench, which the python of a fork side may not have
WARMUP_S = 5.0  # a model this slow is not launch-bound: 3 warm-up calls
WARMUP_AMD_S = 3.0  # warm-up on AMD GPUs, at least: they take 1 s of calls to reach their speed (teed 4.5 -> 0.83 ms)
PROTOCOL = f"first call, {WARMUP} warm-up, peak of all calls, median of {ROUNDS} rounds x median of {RUNS}"
RUNS_AMD, SHORT_AMD_S = 25, 0.1  # timed calls per round on AMD GPUs if a call is shorter: single calls vary by 20 %
PROTOCOL_AMD = PROTOCOL.replace(" warm-up", f" warm-up and at least {WARMUP_AMD_S:g} s of them")
ROUNDS_AMD, SPREAD_AMD = 9, 0.1  # then also up to 9 rounds while they differ by over 10 %: other load comes in bursts
PROTOCOL_AMD += f" ({RUNS_AMD} below {1e3 * SHORT_AMD_S:g} ms, there up to {ROUNDS_AMD} rounds if they differ)"
TOL_MS, TOL_MB, TOL_MB_ABS, TOL_STATIC = 0.05, 0.05, 8, 0.03
SCENES = {  # floor scene prefix -> left image (right: image_3 / im1; flow: the next frame _11), under $FASTFORKS_DATA
    "KITTI": _scene_path(DATA, "KITTI/training/image_2/000000_10.png"),
    "Middlebury": _scene_path(DATA, "Middlebury/MiddEval3/trainingH/Motorcycle/im0.png"),
}
# floor scene prefix -> a mediapipe-assets photo (a synthetic image has no hand / face: the call would time nothing)
PHOTOS = {
    "hand photo": _scene_path(DATA, "mediapipe/woman_hands.jpg"),
    "face photo": _scene_path(DATA, "mediapipe/portrait.jpg"),
}
FILES = {  # floor scene prefix -> a fixed input file of the floor row (not a stereo pair or a hand / face photo)
    "camera.png": _scene_path(DATA, "pose/sam3d/camera.png"),  # sam-3d-body-dinov3-h: skimage camera.png, golden box
    "EdgeTAM repo": _scene_path(DATA, "segmentation/edgetam/truck.jpg"),  # edgetam: truck.jpg 1200x1800
    "COCO val2017 000000013291.jpg": _scene_path(DATA, "coco/val2017/000000013291.jpg"),  # sapiens2-pose: one GT box
}
SAM3D_BOX = [0.0, 62.0, 335.0, 510.0]  # the golden's person box (tools/golden/sam3dbody.py `BOX`)
COCO_POSE_BOX = [288.33, 138.57, 499.11, 300.42]  # the GT person box of 000000013291.jpg (sapiens2-pose floor rows)
VIEWS = {"mapanything-apache": 9, "patchmatchnet": 5}  # multi-view scenes of the floor (other models: 8 views)
SWAPPED = {"patchmatchnet"}  # floor input label is WxH
STANDARD = {  # the task's standard input of docs/benchmarks.md (tools/gen_docs.py `_STD_SIZE`): compile / tensorrt rows
    "stereo": "994x1482",
    "depth": "994x1482",
    "segmentation": "1024x2048",
    "classification": "224x224",
    "features": "224x224",
    "promptable_segmentation": "1024x1024",
    "detection": "800x1344",
    "flow": "1080x1920",
    "matching": "768x1024",
    "matting": "1080x1920",
    "tracking": "480x854",
    "multiview": "8x512x640",
    "interpolation": "1080x1920",
    "retrieval": "480x640",
    "calibration": "1080x1920",
    "restoration": "512x512",
    "ocr": "1080x1920",
    "vision_language": "480x640",
    "edges": "1080x1920",
}
STD_DEFAULT = "1080x1920"  # tools/gen_docs.py `_STD_DEFAULT`: the standard input of tasks without an entry
PROFILE_INPUT = {
    "stereo": "994x1482",
    "depth": "994x1482",
    "segmentation": "512x512",
    "promptable_segmentation": "840x1297",
}
COPY = ("copy", "memcpy", "nchwtonhwc", "nhwctonchw", "transpose", "catarraybatched", "convert", "permute")
SYNC = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "aten::_local_scalar_dense")


def scene_of(r: dict[str, Any]) -> str:
    """The input a row was measured on: a real scene of SCENES or "synthetic" (bench_inputs).

    Rows of one input label on different scenes are different measurements (las2-s 375x1242 portable: KITTI 20.5 ms,
    synthetic 13.9 ms); comparing them hid regressions when a wrong `$FASTFORKS_DATA` fell back to synthetic inputs.
    """
    return next((k for k in SCENES if r.get("scene", "").startswith(k)), "synthetic")


def floor_rows() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in FLOOR.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("regression_floor", True)]


def _px(label: str) -> int:
    """Elements of an input label `HxW` (volumes: `DxHxW`)."""
    n = 1
    for side in label.split("x"):
        n *= int(side)
    return n


def jobs(only: Iterable[str] = (), modes: Iterable[str] = MODES) -> list[dict[str, Any]]:
    """(ref, task, mode) of the floor with its inputs `[{"label", "scene"}]`, smallest first.

    `compile` / `tensorrt` jobs are the refs of the floor's portable rows, with their standard input only.
    """
    out: dict[tuple[str, str], dict[str, Any]] = {}
    rows = floor_rows()
    only, want = _floor_refs(only, rows=rows), set(modes)
    read = (want - set(NEW_MODES)) | ({"portable"} if want & set(NEW_MODES) else set())
    for r in rows:
        if r["mode"] not in read or (only and r["ref"] not in only):
            continue
        if r["input"].count("x") == 2 and r["task"] != "multiview":  # noqa: PLR2004
            continue  # a video row (`FxHxW`, own harness): `lib_inputs` would time one HxW image under its label
        j = out.setdefault((r["ref"], r["mode"]), {"ref": r["ref"], "task": r["task"], "mode": r["mode"], "inputs": []})
        inp = {"label": r["input"], "scene": r.get("scene", "")}
        same = next((i for i in j["inputs"] if i["label"] == inp["label"]), None)
        if same is None:
            j["inputs"].append(inp)
        else:  # one job per input; the latest floor row's scene wins (the row `run` is compared to / replaces)
            same["scene"] = inp["scene"]
    for j in out.values():
        j["inputs"].sort(key=lambda i: _px(i["label"]))
    found = []
    for j in out.values():
        if j["mode"] in want:
            found.append(j)
        if j["mode"] == "portable":
            # the input the site shows first (tools/site_data.py `preferred`): the task's standard, else the largest
            std = next((i for i in j["inputs"] if i["label"] == STANDARD.get(j["task"], STD_DEFAULT)), j["inputs"][-1])
            found += [{**j, "mode": m, "inputs": [std]} for m in NEW_MODES if m in want]
    return found


def _floor_refs(names: Iterable[str], *, rows: list[dict[str, Any]] | None = None) -> set[str]:
    """Floor refs of `--only` names: a floor ref as is, a model id (`geocalib`) as its variant's ref; else an error.

    An unknown name used to select no job, so `run` ended without a row or a message.
    """
    refs = {r["ref"] for r in (floor_rows() if rows is None else rows)}
    out = set()
    for name in names:
        if name not in refs:
            from fastforks._core.registry import resolve_any  # noqa: PLC0415 - only for a name that is no floor ref

            try:
                variant = resolve_any(name)[1]
                name = variant.ref if variant.ref in refs else variant.id  # noqa: PLW2901 - floor rows may omit revision
            except Exception as e:  # noqa: BLE001 - any lookup failure is the same user error
                msg = f"--only {name}: no floor rows and no model of that id ({e})"
                raise SystemExit(msg) from None
            if name not in refs:
                msg = f"--only: model ref {name} has no floor rows in {FLOOR}"
                raise SystemExit(msg)
        out.add(name)
    return out


def files_hash(files: Iterable[str]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        p = ROOT / f
        h.update(f.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<missing>"))
    return h.hexdigest()[:16]


def _commit() -> str:
    r = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    )
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "src"], capture_output=True, text=True, check=False
    )
    return r.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


# Worker side: imports torch lazily.
def _image(path: Path) -> Any:  # noqa: ANN401 - torch tensor (torch is imported lazily)
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).cuda()


def _photo(path: Path, h: int, w: int, device: str = "cuda") -> Any:  # noqa: ANN401 - torch tensor
    """The photo as a uint8 tensor `[3, h, w]` on `device`.

    1080x1920 = scaled to 1080 high on a mid-grey canvas, a square label = resized to it, else as taken.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    img = Image.open(path).convert("RGB")
    if (h, w) == (1080, 1920):
        big = img.resize((round(img.width * 1080 / img.height), 1080), Image.Resampling.BOX)
        canvas = np.full((1080, 1920, 3), 127, np.uint8)
        x0 = (1920 - big.width) // 2
        canvas[:, x0 : x0 + big.width] = np.asarray(big)
        arr = canvas
    elif h == w:
        arr = np.asarray(img.resize((w, h), Image.Resampling.BOX))
    else:
        arr = np.asarray(img)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).to(device)


def _file_inputs(path: Path, h: int, w: int, kw: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The floor row's own file.

    sam-3d-body's camera.png (grey repeated to RGB, float [0, 1], the golden box; the permuted image is not
    contiguous); edgetam's truck.jpg (uint8 as taken, the bench point prompt);
    sapiens2-pose's COCO image (float [0, 1], its one GT box; the synthetic pose input has one box per 128 px of
    width, three at 335x500, a different workload).
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    if path.name == "camera.png":
        grey = np.array(Image.open(path).convert("L"))
        image = torch.from_numpy(np.repeat(grey[..., None], 3, -1)).permute(2, 0, 1).float().div(255).cuda()
        return (image,), {"boxes": torch.tensor([SAM3D_BOX], dtype=torch.float32).cuda()}
    if path.name == "000000013291.jpg":
        image = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1).float().div(255).cuda()
        return (image,), {"boxes": torch.tensor([COCO_POSE_BOX], dtype=torch.float32).cuda()}
    return (_photo(path, h, w),), kw


def lib_inputs(model: Any, task: str, ref: str, inp: dict[str, str]) -> tuple[tuple[Any, ...], dict[str, Any]]:  # noqa: ANN401
    """The call arguments of a floor row: the real scene image(s) it names, else the task's synthetic bench_inputs."""
    from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415

    dims = [int(v) for v in inp["label"].split("x")]
    h, w = dims[-2:]
    views = dims[0] if task == "multiview" and len(dims) == 3 else VIEWS.get(ref, 8)  # noqa: PLR2004 - NxHxW
    if ref in SWAPPED and len(dims) == 2:  # noqa: PLR2004 - historical WxH labels only
        h, w = w, h
    args, kw = bench_inputs(model, BenchSize(h, w, views))
    if (path := next((p for k, p in FILES.items() if inp["scene"].startswith(k)), None)) is not None and path.exists():
        return _file_inputs(path, h, w, kw)
    if (
        photo := next((p for k, p in PHOTOS.items() if inp["scene"].startswith(k)), None)
    ) is not None and photo.exists():
        return (_photo(photo, h, w),), kw  # the floor row's photo, as tools/bench_mediapipe_{hand,face}.py `inputs`
    scene = next((p for k, p in SCENES.items() if inp["scene"].startswith(k)), None)
    if scene is not None and not scene.exists():  # the row is "synthetic" then and is compared to synthetic rows only
        print(f"note: {scene} missing ($FASTFORKS_DATA={DATA}): {ref} {inp['label']} on synthetic inputs", flush=True)
    if scene is not None and scene.exists():  # else the synthetic bench inputs (no local datasets)
        left = _image(scene)
        if task == "flow":
            args = (left, _image(Path(str(scene).replace("_10.png", "_11.png"))))
        else:
            right = Path(str(scene).replace("image_2", "image_3").replace("im0", "im1"))
            args = (left, _image(right)) if task == "stereo" else (left,)
    return args, kw


def _sync() -> None:
    import torch  # noqa: PLC0415

    torch.cuda.synchronize()


def measure(call: Callable[[], Any]) -> dict[str, Any]:
    """First call, WARMUP calls, ROUNDS x RUNS timed calls; the peak covers all of them."""
    import torch  # noqa: PLC0415

    _sync()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    call()
    _sync()
    first = time.perf_counter() - t0
    pf = torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20
    t0 = time.perf_counter()
    for i in itertools.count():
        spent = time.perf_counter() - t0
        enough = i >= WARMUP and spent >= (WARMUP_AMD_S if torch.version.hip else 0)
        if enough or (i >= 3 and spent > WARMUP_S):  # noqa: PLR2004 - see WARMUP_S
            break
        call()
        _sync()
    short_amd = bool(torch.version.hip) and spent < SHORT_AMD_S * i
    runs, most = (RUNS_AMD, ROUNDS_AMD) if short_amd else (RUNS, ROUNDS)
    rounds, allt = [], []
    while len(rounds) < ROUNDS or (len(rounds) < most and max(rounds) > (1 + SPREAD_AMD) * min(rounds)):
        ts = []
        for _ in range(runs):
            _sync()
            t0 = time.perf_counter()
            call()
            _sync()
            ts.append(1e3 * (time.perf_counter() - t0))
        rounds.append(statistics.median(ts))
        allt += ts
    ms = statistics.median(rounds)
    return {
        "ms": round(ms, 3),
        "ms_rounds": [round(t, 3) for t in rounds],
        "noise": round((max(rounds) - min(rounds)) / ms, 4),
        "ms_min": round(min(allt), 3),
        "runs": len(allt),
        "first_call_s": round(first, 3),
        "peak_first_alloc_mb": round(pf[0]),
        "peak_first_reserved_mb": round(pf[1]),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
    }


class _NotCapturedError(Exception):
    """The full call did not use the runner (OCR on a synthetic page without text)."""


def _captured(c: _Capture) -> tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]:
    if (args := c.__dict__["_args"]) is None:
        raise _NotCapturedError
    return args


def core_ms(call: Callable[[], Any]) -> float:
    ts = []
    for _ in range(WARMUP + RUNS):
        _sync()
        t0 = time.perf_counter()
        call()
        _sync()
        ts.append(1e3 * (time.perf_counter() - t0))
    return round(statistics.median(ts[WARMUP:]), 3)


def profile(call: Callable[[], Any], n: int = 3) -> dict[str, Any]:
    """CUDA time shares of `n` calls: copies / casts / layout, other elementwise, memset; host syncs per call."""
    import torch  # noqa: PLC0415
    from torch.profiler import ProfilerActivity  # noqa: PLC0415
    from torch.profiler import profile as tprofile  # noqa: PLC0415

    _sync()
    with tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call()
        _sync()
    kern: dict[str, float] = {}
    syncs = 0
    for e in prof.key_averages():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            kern[e.key] = kern.get(e.key, 0.0) + e.self_device_time_total
        elif any(e.key.startswith(s) for s in SYNC):
            syncs += e.count
    total = sum(kern.values()) or 1.0
    share = {"copy": 0.0, "elementwise": 0.0, "memset": 0.0}
    for k, t in kern.items():
        low = k.lower()
        if any(c in low for c in COPY):
            share["copy"] += t
        elif "elementwise" in low or "reduce_kernel" in low:
            share["elementwise"] += t
        elif "memset" in low or "fill" in low:
            share["memset"] += t
    top = sorted(kern.items(), key=lambda kv: -kv[1])[:8]
    return {
        "cuda_ms_per_call": round(total / 1e3 / n, 3),
        "share": {k: round(v / total, 3) for k, v in share.items()},
        "host_syncs_per_call": round(syncs / n - 1 / n, 2),  # minus the profiler block's own synchronize
        "top": [[k[:110], round(t / total, 3)] for k, t in top],
    }


class _Capture:
    """Stands in for a model's task runner: records the first runner call (`__call__` or one of `METHODS`)."""

    METHODS = frozenset({"labels", "embed", "image_concepts", "predict", "segment_concept"})

    def __init__(self, runner: Any) -> None:  # noqa: ANN401
        self.__dict__["_runner"], self.__dict__["_args"] = runner, None

    def _record(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kw: Any) -> Any:  # noqa: ANN401
            if self.__dict__["_args"] is None:
                self.__dict__["_args"] = (fn, args, kw)
            return fn(*args, **kw)

        return call

    def __call__(self, *args: Any, **kw: Any) -> Any:  # noqa: ANN401
        return self._record(self.__dict__["_runner"])(*args, **kw)

    def run_with_post(self, image: Any, post: Callable[[Any], Any]) -> Any:  # noqa: ANN401
        """Record the restoration runner's input while preserving its public output handling."""
        runner = self.__dict__["_runner"]
        if self.__dict__["_args"] is None:
            self.__dict__["_args"] = (runner, (image,), {})
        return runner.run_with_post(image, post)

    @property
    def __class__(self) -> type:  # ty: ignore[invalid-method-override]
        """The runner's class: the task's `isinstance` checks (mesh results take `runner.faces`) see the runner."""
        return type(self.__dict__["_runner"])

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        value = getattr(self.__dict__["_runner"], name)
        return self._record(value) if name in self.METHODS else value

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: ANN401
        setattr(self.__dict__["_runner"], name, value)


def _src_files() -> list[str]:
    src = ROOT / "src"
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and Path(f).resolve().is_relative_to(src):
            out.add(str(Path(f).resolve().relative_to(ROOT)))
    return sorted(out)


def _sequence_scope(task: str, args: tuple[Any, ...], *, exported: bool = False) -> dict[str, int | str]:
    """Record the actual view or frame count and the fixed tracking export's comparison size."""
    if task == "multiview":
        return {"views": int(args[0].shape[0])}
    if task != "tracking":
        return {}
    video, queries = args
    frames, points = int(video.shape[0]), int(queries.shape[0])
    scope: dict[str, int | str] = {"frames": frames, "queries": points}
    if exported:
        height, width = video.shape[-2:]
        scope.update(
            comparison_input=f"{frames}x{height}x{width}", backend_part=f"{frames} frames with {points} queries"
        )
    return scope


def _read_weights(task: str, ref: str, mode: str) -> None:
    """Read the weight files once: a load from the disk takes seconds to minutes and says nothing about the library."""
    import torch  # noqa: PLC0415

    from fastforks._core import registry  # noqa: PLC0415

    card, variant = registry.resolve(task, ref)
    dtype = card.kernels_dtype_on(torch.device("cuda", 0)) if mode == "kernels" else card.portable_cuda_dtype
    for path in registry.weights(card, variant, half=dtype == "float16"):
        with path.open("rb", buffering=0) as f:
            while f.read(1 << 24):
                pass


def _lib_job(
    spec: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, Callable[[], Any], Callable[[], Any] | None]]]:
    import torch  # noqa: PLC0415

    mode = "portable" if spec["mode"] in NEW_MODES else spec["mode"]
    t0 = time.perf_counter()
    task = importlib.import_module(f"fastforks.{spec['task']}")
    import_s = time.perf_counter() - t0
    _read_weights(spec["task"], spec["ref"], mode)
    t1 = time.perf_counter()
    m = task.load(spec["ref"], mode=mode, device="cuda")
    if spec["mode"] == "compile":
        m.compile()  # the first call compiles (cold: the run gave this process empty caches)
    _sync()
    info = {"import_s": round(import_s, 2), "load_s": round(time.perf_counter() - t1, 2), "weights_cached": True}
    info["backend"] = {"mode": m.backend.mode, "dtype": str(m.backend.dtype), "kernels": list(m.backend.kernels)}
    calls = []
    runner = m._runner  # noqa: SLF001 - the task's own runner contract
    for inp in spec["inputs"]:
        # Each input is built just before its own timing and dropped after it: building all inputs up front held the
        # later, larger ones during every earlier peak (raft-large kernels 375x1242: 133 MiB vs 85 with the
        # 1080x1920 pair held).
        box: dict[str, Any] = {}
        cap = _Capture(runner)

        def inputs(i: dict[str, str] = inp, b: dict[str, Any] = box) -> tuple[tuple[Any, ...], dict[str, Any]]:
            if "args" not in b:
                b["args"] = lib_inputs(m, spec["task"], spec["ref"], i)
                torch.cuda.empty_cache()  # as speed_original after its input prep: peaks of the call, not the build
            return b["args"]

        def full(*, prepare: bool = False, i: Callable[[], Any] = inputs) -> Any:  # noqa: ANN401
            a, k = i()
            if prepare:
                return _sequence_scope(spec["task"], a)
            with torch.inference_mode():
                return m(*a, **k)

        def core(
            *, release: bool = False, c: _Capture = cap, b: dict[str, Any] = box, run: Callable[..., Any] = full
        ) -> Any:  # noqa: ANN401
            # The runner's tensors are recorded here, after the peaks were measured, and dropped again after the
            # core timing: holding them during the full-call rows added two padded fp32 images to every peak.
            if release:
                c.__dict__["_args"] = None
                b.clear()
                return None
            if c.__dict__["_args"] is None:
                m._runner = c  # noqa: SLF001 - records the runner's tensors of this input
                try:
                    run()
                finally:
                    m._runner = runner  # noqa: SLF001
            fn, ca, ck = _captured(c)
            with torch.inference_mode():
                return fn(*ca, **ck)

        # Interactive volumes call session methods on the runner; those methods invoke the network on the original
        # runner instance, not this proxy. Replaying a session method would mutate its state, so omit the core timing.
        interactive = spec["task"] == "volume" and isinstance(m, task.VolumeInteractive)
        calls.append((inp["label"], full, None if interactive else core))
    info["_model"] = m
    return info, calls


def speed_step(model: Any, spec: dict[str, Any], common: dict[str, Any], calls: list[Any], out: Path) -> None:  # noqa: ANN401, C901
    """Timing, peak memory and (on one input) a profile of every input of a loaded model: one row per input.

    The profile runs after the last timed call of the process (a torch profile slows the later calls of its process:
    hrnet kernels 1024x2048 11.8-11.9 ms after a profile vs 11.1 without), so its row is written last.
    """
    import torch  # noqa: PLC0415

    del model  # the calls hold it
    prof_label = PROFILE_INPUT.get(spec["task"], calls[0][0] if calls else "")
    held: tuple[dict[str, Any], Callable[[], Any]] | None = None
    for n, (label, full, core) in enumerate(calls):
        scene = next((i["scene"] for i in spec["inputs"] if i["label"] == label), "")
        real = any(scene.startswith(k) and p.exists() for k, p in {**SCENES, **FILES, **PHOTOS}.items())
        row = {**common, "input": label, "scene": scene if real else "synthetic", "first_call_cold": n == 0}
        try:
            if spec["side"] == "lib":
                from fastforks._core import kernels  # noqa: PLC0415

                kernels.reset_fallbacks()
            if spec["side"] == "lib":
                row |= full(prepare=True) or {}  # this input only (lib side)
            row |= measure(full)
            if core is not None:
                with contextlib.suppress(_NotCapturedError):
                    row |= {"core_skipped": True} if spec.get("no_core") else {"core_ms": core_ms(core)}
                core(release=True)
            if spec["side"] == "lib" and (fb := kernels.fallbacks()):
                row["fallbacks"] = {f"{a}:{b}": v for (a, b), v in fb.items()}
            if label == prof_label and not spec.get("no_profile"):
                held = row, full
        except Exception as e:  # noqa: BLE001 - recorded as an error row; larger inputs still run
            _fail(row, spec, f"run: {type(e).__name__}: {e}")
        if spec["mode"] == "compile" and "first_call_s" in row:
            row["compile_s"] = row["first_call_s"]
        if held is None or held[0] is not row:
            _append(out, row)
        gc.collect()
        torch.cuda.empty_cache()
    if held is not None:
        row, full = held
        try:
            row["profile"] = profile(full)
        except Exception as e:  # noqa: BLE001 - the timing stays valid
            row["profile"] = {"error": f"{type(e).__name__}: {e}"[:600]}
        _append(out, row)


def _fail(row: dict[str, Any], spec: dict[str, Any], msg: str) -> None:
    """Record a failure: `fails: <short reason>` for compile / tensorrt rows, else the long `error`."""
    if spec["mode"] in NEW_MODES:
        print("FAIL (full):", msg[-3000:], flush=True)  # the row keeps 160 characters; the log keeps the cause
        row["fails"] = " ".join(msg.split())[:160]
    else:
        row["error"] = msg[:600]


def _net_input(model: Any, task: str, full: Callable[[], Any], label: str) -> tuple[int, int, int]:  # noqa: ANN401
    """(batch or views, h, w) of the image the network takes in one timed call (`module()` takes the same).

    The runner's first image argument (classification: the crop, multi-view: `[views, 3, H, W]`); detection and OCR,
    whose `module()` starts after the resize, and pose, whose `module()` takes the box crops: the first 3-channel
    image a submodule gets, if one does (R-CNN: the runner's). Flow modules take the public source pair and
    perform scaling, resizing, padding and output restoration inside the graph.
    """
    if task == "flow":
        height, width = (int(side) for side in label.split("x"))
        return 1, height, width

    if size := getattr(model._runner, "landmark_size", None):  # noqa: SLF001 - two-stage landmarkers: `module()` = crop net
        return 1, size, size

    import torch  # noqa: PLC0415

    if model.card.family == "clipseg":
        # The engine starts after image resize and takes a separately prepared text embedding.
        height, width = model.size_range().export_size
        return 1, height, width

    seen: list[torch.Size] = []

    def hook(_mod: Any, args: tuple[Any, ...]) -> None:  # noqa: ANN401
        x = args[0] if args else None
        if not seen and isinstance(x, torch.Tensor) and x.ndim == 4 and x.shape[1] == 3:  # noqa: PLR2004
            seen.append(x.shape)

    runner = model._runner  # noqa: SLF001 - the task's own runner contract
    cap = model._runner = _Capture(runner)  # noqa: SLF001
    hooked = task in {"detection", "pose", "ocr"}
    handle = torch.nn.modules.module.register_module_forward_pre_hook(hook) if hooked else None
    try:
        full()
    finally:
        model._runner = runner  # noqa: SLF001
        if handle is not None:
            handle.remove()
    args = cap.__dict__["_args"][1]
    if task == "tracking":  # the runner takes (frames fn, n, size (H, W), queries): `module()` takes the whole video
        return 1, *(int(v) for v in args[2])
    seen += [a.shape for a in args if isinstance(a, torch.Tensor)][:1]
    n, _, h, w = seen[0]
    return n, h, w


def _float_diff(want: Any, got: Any) -> tuple[int, int, int, float, float, float]:  # noqa: ANN401 - torch tensors
    """`(bad, mismatch, n_finite, max_abs, sum_abs, ref_max)` of `got` against `want`.

    bad = nonfinite where `want` is finite, mismatch = `want`'s nonfinite values not reproduced; the error sums run
    over the elements finite in both. In chunks of 2**24 elements: whole-tensor masks and copies of a 1.2 GiB logit
    map needed > 14 GiB.
    """
    import torch  # noqa: PLC0415

    w, g = want.float().flatten(), got.float().flatten()
    bad = mismatch = n_finite = 0
    max_abs = sum_abs = ref_max = 0.0
    for lo in range(0, w.numel(), 2**24):
        wc, gc_ = w[lo : lo + 2**24], g[lo : lo + 2**24]
        bad += (~torch.isfinite(gc_) & torch.isfinite(wc)).sum().item()
        mismatch += ((~torch.isfinite(wc)) & ~((wc == gc_) | (torch.isnan(wc) & torch.isnan(gc_)))).sum().item()
        finite = torch.isfinite(wc) & torch.isfinite(gc_)
        if finite.any():
            d = (gc_[finite] - wc[finite]).abs()
            n_finite += d.numel()
            max_abs = max(max_abs, d.max().item())
            sum_abs += d.sum(dtype=torch.float64).item()
            ref_max = max(ref_max, wc[finite].abs().max().item())
    return bad, mismatch, n_finite, max_abs, sum_abs, ref_max


def trt_output_diagnostics(model: Any, inputs: tuple[Any, ...], actual: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """Record per-output error against eager; task-level accuracy still determines whether it is acceptable."""
    return _trt_compare(_trt_reference(model, inputs), actual)


def _trt_reference(model: Any, inputs: tuple[Any, ...]) -> dict[str, Any]:  # noqa: ANN401
    """Retain eager outputs on the host while the engine runs without the eager model."""
    import torch  # noqa: PLC0415

    from fastforks._core.export import flat_outputs, output_names  # noqa: PLC0415

    module = model.module()
    with torch.inference_mode():
        expected = module(*inputs)
    names = output_names(model, module, expected)
    return {name: x.detach().cpu() for name, x in zip(names, flat_outputs(expected), strict=True)}


def _trt_compare(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """Compare every output after releasing the engine."""
    names = list(expected)
    if set(names) != set(actual):
        msg = f"TensorRT output names {sorted(actual)} differ from eager {sorted(names)}"
        raise ValueError(msg)
    result = {}
    for name, want in expected.items():
        got = actual[name].detach().cpu()
        if want.shape != got.shape:
            msg = f"TensorRT output {name} shape {tuple(got.shape)} differs from eager {tuple(want.shape)}"
            raise ValueError(msg)
        if not want.numel():
            result[name] = {"elements": 0}
            continue
        if not want.is_floating_point():
            unequal = (got != want).sum().item()
            result[name] = {"unequal": unequal, "elements": want.numel()}
            continue
        bad, mismatch, n_finite, max_abs, sum_abs, ref_max = _float_diff(want, got)
        if bad:
            msg = f"TensorRT output {name} has {bad} nonfinite values where eager is finite"
            raise ValueError(msg)
        if mismatch:
            msg = f"TensorRT output {name} does not match eager's nonfinite values"
            raise ValueError(msg)
        if not n_finite:
            msg = f"TensorRT output {name} has no finite values to compare"
            raise ValueError(msg)
        result[name] = {"max_abs": max_abs, "mean_abs": sum_abs / n_finite, "ref_max_abs": ref_max}
    return {"status": "recorded; task accuracy not yet validated", "outputs": result}


def _device_available() -> int:
    """Free bytes plus the PyTorch allocator's reservation, to isolate non-PyTorch memory changes."""
    import torch  # noqa: PLC0415

    _sync()
    return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()


def _trt_peaks(row: dict[str, Any], before: int, after: int) -> None:
    """Add resident TensorRT memory once to both first-call and warmed PyTorch peaks."""
    row["device_mb"] = max(0, round((before - after) / 2**20))
    for phase in ("first_", ""):
        for k in ("alloc", "reserved"):
            key = f"peak_{phase}{k}_mb"
            row[f"torch_{key}"] = row[key]
            row[key] += row["device_mb"]


def _tracking_inputs(model: Any, h: int, w: int) -> tuple[Any, ...]:  # noqa: ANN401
    """The same fixed video and queries used for full-call timing."""
    from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415

    inputs, kw = bench_inputs(model, BenchSize(h, w))
    if kw:
        msg = "tracking exports require positional video and query tensors"
        raise ValueError(msg)
    return inputs


def trt_step(model: Any, spec: dict[str, Any], common: dict[str, Any], calls: list[Any], out: Path) -> None:  # noqa: ANN401
    """Write the ONNX graph and exact example inputs before the export process exits.

    ONNX export can retain model parameters beyond the last eager call. Build and measure in another
    worker so those allocations neither count towards the engine peak nor limit the available workspace.
    """
    import torch  # noqa: PLC0415

    label = spec["inputs"][0]["label"]
    row = {**common, "input": label, "scene": "synthetic", "first_call_cold": True}
    try:
        tmp = Path(spec["trt_dir"])
        n, h, w = _net_input(model, spec["task"], calls[0][1], label)
        if f"{h}x{w}" != label:
            row["net_input"] = f"{h}x{w}"
        if n > 1:
            row["views"] = n
        if spec["task"] == "tracking":
            # Use the portable timing workload. The public export example is a smaller clip with
            # fewer queries, so its engine cannot be compared to the full tracking benchmark.
            from fastforks._core.export import export_onnx  # noqa: PLC0415

            inputs = _tracking_inputs(model, h, w)
            row.update(_sequence_scope(spec["task"], inputs))
            row["backend_part"] = f"{row['frames']} frames with {row['queries']} queries"
            t0 = time.perf_counter()
            export_onnx(model, tmp / "model.onnx", h, w, inputs=inputs)
        else:
            inputs = model.example_inputs(h, w, batch=n)
            row.update(_sequence_scope(spec["task"], inputs, exported=True))
            t0 = time.perf_counter()
            model.export_onnx(tmp / "model.onnx", h, w, batch=n)
        row["onnx_export_s"] = round(time.perf_counter() - t0, 1)
        torch.save(tuple(x.detach().cpu() for x in inputs), tmp / "inputs.pt")
        torch.save(_trt_reference(model, inputs), tmp / "reference.pt")
        (tmp / "job.json").write_text(json.dumps(row), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 - record export failures without starting the engine worker
        _fail(row, spec, f"{type(e).__name__}: {e}")
        _append(out, row)


def _save_engine(engine: Path, directory: Path) -> str:
    """Save a measured TensorRT plan by digest for a separate accuracy run."""
    from fastforks._core.files import sha256_of  # noqa: PLC0415

    digest = sha256_of(engine)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest}.engine"
    if not target.exists():
        # Copy into this directory first so an interrupted copy cannot leave a partial engine.
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            copy = Path(tmp) / "model.engine"
            shutil.copyfile(engine, copy)
            with contextlib.suppress(FileExistsError):  # concurrent save of the same engine, verify it below
                os.link(copy, target)
    if sha256_of(target) != digest:
        msg = f"engine digest mismatch at {target}"
        raise ValueError(msg)
    return digest


def _trt_engine(spec: dict[str, Any]) -> int:
    """Build and time only the exported graph, using the inputs saved by the export worker."""
    import torch  # noqa: PLC0415

    from fastforks._core.export import TensorRTEngine, all_nan, build_tensorrt  # noqa: PLC0415

    tmp = Path(spec["trt_dir"])
    row = json.loads((tmp / "job.json").read_text(encoding="utf-8"))
    try:
        torch.manual_seed(0)
        inputs = torch.load(tmp / "inputs.pt", map_location="cuda", weights_only=True)
        t0 = time.perf_counter()
        engine_path = build_tensorrt(tmp / "model.onnx", tmp / "model.engine")
        row["engine_build_s"] = round(time.perf_counter() - t0, 1)
        row["engine_mb"] = round(engine_path.stat().st_size / 2**20)
        gc.collect()
        torch.cuda.empty_cache()
        row["memory_protocol"] = "isolated engine, PyTorch peak plus resident non-PyTorch memory"
        row["pre_engine_alloc_mb"] = round(torch.cuda.memory_allocated() / 2**20)
        before = _device_available()
        engine = TensorRTEngine(engine_path)
        row |= measure(lambda e=engine: e(*inputs))
        _trt_peaks(row, before, _device_available())
        outputs = engine.run(*inputs)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        if all_nan(outputs) is not None:
            _fail(row, spec, "wrong output: an engine output is all NaN")
        else:
            expected = torch.load(tmp / "reference.pt", map_location="cpu", weights_only=True)
            row["numeric_check"] = _trt_compare(expected, outputs)
            del expected
        del outputs
        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        again = TensorRTEngine(engine_path)
        row["engine_load_s"] = round(time.perf_counter() - t0, 3)
        t0 = time.perf_counter()
        again.run(*inputs)
        _sync()
        row["engine_first_call_s"] = round(time.perf_counter() - t0, 3)
        if spec.get("save_engines") and "fails" not in row:
            row["engine_sha256"] = _save_engine(engine_path, Path(spec["save_engines"]))
    except Exception as e:  # noqa: BLE001 - record engine failures with the original export metadata
        _fail(row, spec, f"{type(e).__name__}: {e}")
    _append(Path(spec["out"]), row)
    return 0


def _short(name: str) -> str:
    """A kernel name without its template / argument lists (same kernel family across shapes and builds)."""
    name = name.removeprefix("void ").replace("(anonymous namespace)::", "")
    cut = min((i for i in (name.find("<"), name.find("(")) if i > 0), default=len(name))
    return name[:cut][:120]


def _top_op(e: Any) -> str:  # noqa: ANN401 - a profiler FunctionEvent
    """`outermost/innermost` op of a kernel's launching CPU op (e.g. `aten::linear/aten::addmm`)."""
    top = e
    while top.cpu_parent is not None:
        top = top.cpu_parent
    return e.name if top is e else f"{top.name}/{e.name}"


def trace(call: Callable[[], Any], n: int = 3) -> dict[str, Any]:
    """Warm wall time, summed CUDA kernel time and its groups (by kernel family, by launching op) of one call.

    Mean over `n` profiled calls; kernels without a launching op (CUDA graph replays, ctypes / driver launches)
    are grouped under the op `-`. `gap_ms` = wall - kernel time: launch, Python and host-sync overhead (negative
    when kernels overlap).
    """
    import torch  # noqa: PLC0415
    from torch.profiler import ProfilerActivity  # noqa: PLC0415
    from torch.profiler import profile as tprofile  # noqa: PLC0415

    for _ in range(WARMUP):
        call()
    ts = []
    for _ in range(RUNS):
        _sync()
        t0 = time.perf_counter()
        call()
        _sync()
        ts.append(1e3 * (time.perf_counter() - t0))
    with tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call()
        _sync()
    kern: dict[str, list[float]] = {}
    ops: dict[str, list[float]] = {}
    total = attributed = 0.0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            g = kern.setdefault(_short(e.name), [0.0, 0])
            us = e.time_range.end - e.time_range.start
            g[0] += us
            g[1] += 1
            total += us
        elif e.kernels:
            g = ops.setdefault(_top_op(e), [0.0, 0])
            for k in e.kernels:
                g[0] += k.duration
                g[1] += 1
                attributed += k.duration
    if total - attributed > 0:
        ops["-"] = [total - attributed, -1]  # count unknown
    wall = statistics.median(ts)

    def per_call(d: dict[str, list[float]]) -> dict[str, list[float]]:
        return {
            k: [round(v[0] / 1e3 / n, 4), round(v[1] / n, 1)] for k, v in sorted(d.items(), key=lambda kv: -kv[1][0])
        }

    return {
        "wall_ms": round(wall, 3),
        "kernel_ms": round(total / 1e3 / n, 3),
        "gap_ms": round(wall - total / 1e3 / n, 3),
        "launches": round(sum(v[1] for v in kern.values()) / n, 1),
        "kernels": per_call(kern),
        "ops": per_call(ops),
    }


def trace_step(model: Any, spec: dict[str, Any], common: dict[str, Any], calls: list[Any], out: Path) -> None:  # noqa: ANN401
    """`run --trace-diff`: one row per call kind (full; lib also core) with the kernel groups of `trace`."""
    import torch  # noqa: PLC0415

    del model, spec  # the calls hold the model
    for label, full, core in calls:
        for which, call in (("full", full), ("core", core)):
            if call is None:
                continue
            row = {**common, "input": label, "which": which}
            try:
                call()  # the first call (core: replays the tensors the full call captured)
                row |= trace(call)
            except Exception as e:  # noqa: BLE001 - recorded as an error row
                row["error"] = f"trace: {type(e).__name__}: {e}"[:600]
            _append(out, row)
        gc.collect()
        torch.cuda.empty_cache()


MODEL_STEPS: list[Callable[[Any, dict[str, Any], dict[str, Any], list[Any], Path], None]] = [speed_step]
"""Per-model steps of a worker, run on the already loaded model (e.g. a golden output check can be appended)."""


def _warm_step(model: Any, spec: dict[str, Any], common: dict[str, Any], calls: list[Any], out: Path) -> None:  # noqa: ANN401
    del model
    row = {**common, "input": calls[0][0]}
    t0 = time.perf_counter()
    try:
        calls[0][1]()
        _sync()
        row["first_call_s"] = round(time.perf_counter() - t0, 3)
    except Exception as e:  # noqa: BLE001 - recorded as a failed row
        _fail(row, spec, f"{type(e).__name__}: {e}")
    _append(out, row)


def worker(spec: dict[str, Any]) -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if spec.get("trt_engine"):
        return _trt_engine(spec)
    t0 = time.perf_counter()
    import torch  # noqa: PLC0415

    torch_import_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    torch.manual_seed(0)
    torch.zeros(1, device="cuda").sum().item()
    cuda_init_s = time.perf_counter() - t0
    gc.collect()
    base = torch.cuda.memory_allocated() / 2**20
    common = {
        "side": spec["side"],
        "ref": spec["ref"],
        "task": spec["task"],
        "mode": spec["mode"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "date": time.strftime("%F"),
        "protocol": PROTOCOL_AMD if torch.version.hip else PROTOCOL,
        "cold": not spec.get("warm_worker", False),  # grouped golden-only workers may reuse a process
        "torch_import_s": round(torch_import_s, 2),
        "cuda_init_s": round(cuda_init_s, 2),
    }
    out = Path(spec["out"])
    t0 = time.perf_counter()
    try:
        if spec["side"] == "lib":
            info, calls = _lib_job(spec)
            common["commit"] = spec["commit"]
        else:
            plugin = _plugin(spec["forks"])
            info, fcalls = plugin.fork_job(spec, spec["task"], [i["label"] for i in spec["inputs"]])
            calls = [(lab, c, None) for lab, c in fcalls]
            common |= {"commit": info.pop("commit", "fork"), "fork_key": spec["fork_key"]}
            info["load_s"] = round(time.perf_counter() - t0, 2)  # the fork's own imports included
    except Exception as e:  # noqa: BLE001 - recorded as an error row
        row = {**common, "input": spec["inputs"][0]["label"] if spec["mode"] in NEW_MODES else "-"}
        _fail(row, spec, f"load: {type(e).__name__}: {e}")
        _append(out, row)
        return 0
    model = info.pop("_model", None)
    if spec["side"] == "lib":
        files = _src_files()
        k = json.dumps(info["backend"]["kernels"]) + torch.__version__
        common |= {"code_hash": files_hash(files) + hashlib.sha256(k.encode()).hexdigest()[:8], "files": files}
    common |= {**info, "base_alloc_mb": round(base)}
    if spec.get("warm"):  # warm-cache start: only the first call (the compile of an already cached graph)
        _warm_step(model, spec, common, calls, out)
        return 0
    steps = [trace_step] if spec.get("trace") else [trt_step] if spec["mode"] == "tensorrt" else MODEL_STEPS
    for step in steps:
        step(model, spec, common, calls, out)
    del model, calls
    return 0


def _append(out: Path, row: dict[str, Any]) -> None:
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(
        json.dumps({k: v for k, v in row.items() if k not in ("files", "profile", "kernels", "ops")})[:300], flush=True
    )


def _plugin(path: str) -> Any:  # noqa: ANN401 - a module
    s = importlib.util.spec_from_file_location("speed_check_forks", path)
    if s is None or s.loader is None:
        msg = f"cannot import {path}"
        raise ImportError(msg)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


# Orchestration: no torch.
def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _done(rows: list[dict[str, Any]], side: str, job: dict[str, Any], fork_key: str = "") -> bool:
    """All inputs have the requested measurements on the current code or fork key."""
    got = set()
    for r in rows:
        if r.get("side") != side or r["ref"] != job["ref"] or r["mode"] != job["mode"] or "error" in r:
            continue
        if r.get("core_skipped") and not job.get("no_core"):
            continue
        if side == "lib" and r.get("code_hash", "")[:16] != files_hash(r.get("files", [])):
            continue
        if side != "lib" and r.get("fork_key") != fork_key:
            continue
        got.add(r["input"])
    return {i["label"] for i in job["inputs"]} <= got


def _changed(rows: list[dict[str, Any]], job: dict[str, Any], since: str) -> bool:
    diff = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", since, "--", "src"], capture_output=True, text=True, check=True
    )
    changed = set(diff.stdout.split())
    files = next(
        (r["files"] for r in rows if r.get("side") == "lib" and r["ref"] == job["ref"] and r.get("files")), None
    )
    return files is None or bool(changed & set(files))


def _warm_start(a: argparse.Namespace, spec: dict[str, Any], cmd: list[str], env: dict[str, str], cache: str) -> None:
    """Second start of a compile job on the caches the first one filled: `compile_warm_s` = its first call."""
    tmp = Path(cache) / "warm.jsonl"
    cmd2 = [*cmd[:-1], json.dumps({**spec, "out": str(tmp), "warm": True})]
    try:
        subprocess.run(cmd2, env=env, timeout=a.timeout, check=False)
    except subprocess.TimeoutExpired:
        return
    got = read_rows(tmp)
    if not got or got[0].get("first_call_s") is None:
        return
    rows = read_rows(a.out)
    rows[-1]["compile_warm_s"] = got[0]["first_call_s"]
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run_worker(spec: dict[str, Any], cmd: list[str], env: dict[str, str], timeout: float) -> int:
    """A single deadline and the same command prefix for export and standalone TensorRT inference."""
    if spec["mode"] != "tensorrt" or spec.get("trace") or spec["side"] != "lib":
        return subprocess.run(cmd, env=env, timeout=timeout, check=False).returncode
    with tempfile.TemporaryDirectory(prefix="ff-trt-") as tmp:
        start = time.monotonic()
        export = {**spec, "trt_dir": tmp}
        rc = subprocess.run([*cmd[:-1], json.dumps(export)], env=env, timeout=timeout, check=False).returncode
        if rc or not (Path(tmp) / "job.json").is_file():
            return rc
        timing = {**export, "trt_engine": True}
        remaining = max(0.0, timeout - (time.monotonic() - start))
        return subprocess.run([*cmd[:-1], json.dumps(timing)], env=env, timeout=remaining, check=False).returncode


def _launch(a: argparse.Namespace, spec: dict[str, Any], cmd: list[str], env: dict[str, str]) -> None:
    """Launch a job and record a crash or timeout without a row as a failure."""
    prebuilt = getattr(
        a, "cache_dir", ""
    )  # a cache filled by an earlier (unlocked) cold run: this start is the warm one
    cache = (prebuilt or tempfile.mkdtemp(prefix="ff-compile-cache-")) if spec["mode"] == "compile" else ""
    if cache:  # empty Inductor / Triton caches: the first call is a cold compile
        env |= {"TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor", "TRITON_CACHE_DIR": f"{cache}/triton"}
    cache_keep = cache if getattr(a, "warm_start", False) and not prebuilt else ""  # kept for the warm-cache start
    before = len(read_rows(a.out))
    try:
        rc = _run_worker(spec, cmd, env, a.timeout)
    except subprocess.TimeoutExpired:
        rc = "timeout"
    finally:
        if cache and not cache_keep and not prebuilt:
            shutil.rmtree(cache, ignore_errors=True)
    if rc == 0 and cache_keep and len(read_rows(a.out)) == before + 1:
        _warm_start(a, spec, cmd, env, cache_keep)
    if cache_keep:
        shutil.rmtree(cache_keep, ignore_errors=True)
    if (
        prebuilt and a.cold_from and rc == 0 and len(read_rows(a.out)) == before + 1
    ):  # cold time from the unlocked build run
        rows, cold = read_rows(a.out), next(iter(read_rows(Path(a.cold_from))[::-1]), {})
        if cold.get("compile_s") and "fails" not in cold:
            rows[-1] |= {"compile_warm_s": rows[-1].get("compile_s"), "compile_s": cold["compile_s"]}
            a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if rc == 0 or len(read_rows(a.out)) != before:
        return
    row = {
        "side": spec["side"],
        "ref": spec["ref"],
        "task": spec["task"],
        "mode": spec["mode"],
        "date": time.strftime("%F"),
    }
    if spec["mode"] in NEW_MODES:
        why = f"timeout after {a.timeout:g} s" if rc == "timeout" else f"worker rc={rc}"
        row |= {"input": spec["inputs"][0]["label"], "fails": why}
    else:
        row |= {"input": "-", "fork_key": spec["fork_key"], "error": f"worker rc={rc}"}
    _append(a.out, row)


def run(a: argparse.Namespace) -> int:
    rows = read_rows(a.out)
    todo = jobs(a.only, a.modes)
    if a.changed_since:
        todo = [j for j in todo if _changed(rows, j, a.changed_since)]
    forks = _plugin(a.forks).FORKS if a.forks else {}
    commit = _commit()
    prefix = shlex.split(a.prefix)
    for n, job in enumerate(todo):
        if a.trace_diff:  # the profile input of the task (else the smallest)
            pick = PROFILE_INPUT.get(job["task"], "")
            job["inputs"] = [i for i in job["inputs"] if i["label"] == pick] or job["inputs"][:1]
        sides = ["lib"] + (["fork"] if (job["ref"], job["mode"]) in forks and "fork" in a.sides else [])
        sides = [s for s in sides if s in a.sides]
        if n % 2:
            sides.reverse()
        for side in sides:
            fk = forks.get((job["ref"], job["mode"]), {})
            key = str(fk.get("key", ""))
            if not a.force and _done(rows, side, job | {"no_core": a.no_core}, key):
                continue
            spec = {
                **job,
                "side": side,
                "out": str(a.out),
                "commit": commit,
                "forks": a.forks,
                "no_profile": a.no_profile or job["mode"] in NEW_MODES,
                "no_core": a.no_core,
                "trace": a.trace_diff,
            }
            if job["mode"] == "tensorrt" and side == "lib" and getattr(a, "save_engines", None):
                spec["save_engines"] = str(a.save_engines.resolve())
            spec["fork_key"] = key
            env = {**os.environ, **(fk.get("env", {}) if side == "fork" else {})}
            py = fk["python"] if side == "fork" else sys.executable
            if side == "lib":
                env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
            print(f"== {side} {job['ref']} {job['mode']} {time.strftime('%T')}", flush=True)
            _launch(a, spec, [*prefix, py, str(Path(__file__).resolve()), "worker", json.dumps(spec)], env)
            rows = read_rows(a.out)
    return check(a.out) if a.check else 0


def _key(r: dict[str, Any]) -> tuple[str, str, str]:
    return r["ref"], r["mode"], r["input"]


def _floor_index() -> dict[tuple[str, str, str], dict[str, Any]]:
    return {_key(r): r for r in floor_rows() if r["mode"] in MODES}


def latest(rows: list[dict[str, Any]], side: str = "lib") -> dict[tuple[str, str, str], dict[str, Any]]:
    out = {}
    for r in rows:
        if r.get("side") == side and "error" not in r:
            out[r["ref"], r["mode"], r["input"]] = r
    return out


def check(path: Path) -> int:
    floor = {(*_key(r), scene_of(r)): r for r in floor_rows() if r["mode"] in MODES}
    bad = 0
    for key, r in sorted(latest(read_rows(path)).items()):
        f = floor.get((*key, scene_of(r)))
        if f is None:
            continue
        tol = 1 + max(TOL_MS, r.get("noise", 0))
        msgs = []
        if r["ms"] > f["ms"] * tol:
            msgs.append(f"ms {r['ms']:.2f} > floor {f['ms']:.2f} x {tol:.3f}")
        msgs += [
            f"{k} {r[k]} > floor {f[k]}"
            for k in ("peak_alloc_mb", "peak_reserved_mb")
            if f.get(k) and r.get(k, 0) > max(f[k] * (1 + TOL_MB), f[k] + TOL_MB_ABS)
        ]
        new, old = (r.get("backend") or {}).get("dtype"), (f.get("backend") or {}).get("dtype")
        if new and old and new != old:  # a dtype change is a different measurement, not a speed change
            msgs.append(f"dtype {new} != floor {old}")
        if msgs:
            bad += 1
            print("REGRESSION", *key, "; ".join(msgs))
    errors = [r for r in read_rows(path) if r.get("side") == "lib" and "error" in r]
    for r in errors:
        print("ERROR", r["ref"], r["mode"], r.get("input"), r["error"][:160])
    print(f"{bad} regressions, {len(errors)} error rows")
    return 1 if bad else 0


def static_violations() -> list[tuple[str, str]]:
    """(key, message) of floor rows slower than a mode they must not lose to (same ref, input and scene)."""
    by: dict[tuple[str, str, str], dict[str, float]] = {}
    for r in floor_rows():
        if "ms" in r:  # an OOM original has no time
            by.setdefault((r["ref"], r["input"], scene_of(r)), {})[r["mode"]] = r["ms"]
    out = []
    for (ref, inp, _scene), ms in sorted(by.items()):
        origs = [m for m in ("upstream", "upstream-default") if m in ms]
        orig = min(origs, key=ms.__getitem__) if origs else ""
        pairs = [("kernels", "portable")] + [(m, orig) for m in MODES if orig]
        for slow, ref_mode in pairs:
            if slow in ms and ref_mode in ms and ms[slow] > ms[ref_mode] * (1 + TOL_STATIC):
                key = f"{ref} {inp} {slow} vs {ref_mode}"
                out.append((key, f"{ms[slow]:.2f} ms vs {ms[ref_mode]:.2f} ms ({ms[slow] / ms[ref_mode] - 1:+.1%})"))
    return out


def static() -> int:
    allow = json.loads(ALLOW.read_text(encoding="utf-8")) if ALLOW.exists() else {}
    bad = [(k, m) for k, m in static_violations() if k not in allow]
    for k, m in bad:
        print("VIOLATION", k, m)
    stale = sorted(set(allow) - {k for k, _ in static_violations()})
    for k in stale:
        print("STALE allowlist entry (no longer a violation):", k)
    print(f"{len(bad)} violations not in {ALLOW.name}, {len(stale)} stale entries")
    return 1 if bad or stale else 0


FLOOR_KEYS = (
    "ref", "task", "mode", "input", "scene", "ms", "ms_min", "runs", "noise", "peak_alloc_mb", "peak_reserved_mb",
    "peak_first_alloc_mb", "peak_first_reserved_mb", "import_s", "load_s", "weights_cached", "first_call_s", "cold",
    "backend",
    "protocol", "gpu", "torch", "date", "commit", "frames", "views", "queries", "comparison_input", "backend_part",
    "engine_sha256",
)  # fmt: skip


def export(path: Path, source: str, command: str) -> int:
    """The latest library rows of `path` as floor rows (docs/data/speed.jsonl fields), JSON lines on stdout."""
    for r in latest(read_rows(path)).values():
        print(json.dumps({**{k: r[k] for k in FLOOR_KEYS if k in r}, "source": source, "command": command}))
    return 0


def report(path: Path) -> int:
    rows = read_rows(path)
    lib, fork = latest(rows, "lib"), latest(rows, "fork")
    print(
        "| ref | mode | input | fork ms | fork MB alloc/res | library ms (core) | library MB | ratio | noise |", end=""
    )
    print(" verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(set(lib) & set(fork)):
        a, b = lib[key], fork[key]
        cmp_ms = a["core_ms"] if b.get("compare") == "core" and "core_ms" in a else a["ms"]
        ratio = cmp_ms / b["ms"]
        band = max(a.get("noise", 0), b.get("noise", 0))
        verdict = "slower" if ratio > 1 + TOL_STATIC + band else "ok"
        mem = a["peak_alloc_mb"] > b["peak_alloc_mb"] * 1.05 + TOL_MB_ABS
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {b['ms']:.2f} | {b['peak_alloc_mb']}/{b['peak_reserved_mb']} | "
            f"{a['ms']:.2f} ({a.get('core_ms', '-')}) | {a['peak_alloc_mb']}/{a['peak_reserved_mb']} | {ratio:.3f} | "
            f"{band:.3f} | {verdict}{' +mem' if mem else ''} |"
        )
    return 0


TRACE_REL, TRACE_ABS = 0.10, 0.05  # a group is flagged when the library spends > 10 % and > 0.05 ms more than the fork


KERNEL_CLASSES = (  # first match wins: substring of the lower-case kernel family name
    ("attention", ("flash", "fmha", "attention", "sdpa")),
    ("conv", ("conv", "fprop", "dgrad", "wgrad", "implicit", "winograd", "nhwckrsc", "cudnn")),
    # `fused_kernel` runs convs too
    ("gemm", ("gemm", "gemv", "cutlass", "cublas", "matmul", "splitk", "xmma", "fused_kernel")),
    ("layout / copy", COPY),
    ("norm", ("norm",)),
    ("softmax", ("softmax",)),
    ("index / scatter", ("gather", "scatter", "index")),
    ("reduce", ("reduce",)),
    ("elementwise", ("elementwise",)),
    ("memset", ("memset", "fill")),
)


def _groups(r: dict[str, Any], level: str) -> dict[str, list[float]]:
    """Kernel time groups of a trace row by `class`, `kernel` (family name) or `op` (launching op).

    Classes (KERNEL_CLASSES) stay comparable when one kernel replaces another of its kind (a fused GEMM for cuBLAS).
    """
    if level != "class":
        return r["kernels" if level == "kernel" else "ops"]
    out: dict[str, list[float]] = {}
    for name, (ms, n) in r["kernels"].items():
        low = name.lower()
        c = next((c for c, keys in KERNEL_CLASSES if any(k in low for k in keys)), "other")
        g = out.setdefault(c, [0.0, 0])
        g[0], g[1] = round(g[0] + ms, 4), g[1] + n
    return out


def trace_diff(path: Path, top: int = 20) -> int:
    """Per model: wall / kernel / gap time of both `run --trace-diff` sides and the groups the library loses.

    Groups where the library spends more than the fork, also when it is faster in total: kernel classes (all), kernel
    families and launching ops present on both sides (a family only one side has is a replacement: see its class).
    The library side is its full call, or its runner alone where the fork row says `compare: core`.
    """
    rows = [r for r in read_rows(path) if "error" not in r and "kernels" in r]
    fork = {(r["ref"], r["mode"], r["input"]): r for r in rows if r["side"] == "fork"}
    lib = {(r["ref"], r["mode"], r["input"], r["which"]): r for r in rows if r["side"] == "lib"}
    flags = []
    print(
        "| ref | mode | input | wall lib / fork ms | kernels lib / fork ms | gap lib / fork ms | launches lib / fork |",
        end="",
    )
    print(" flagged groups (extra ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for key, b in sorted(fork.items()):
        a = lib.get((*key, b.get("compare", "full"))) or lib.get((*key, "full"))
        if a is None:
            continue
        got = []
        for level in ("class", "kernel", "op"):
            ga, gb = _groups(a, level), _groups(b, level)
            names = set(ga) | set(gb) if level == "class" else (set(ga) & set(gb)) - {"-"}
            for g in names:
                la, lb = ga.get(g, [0, 0]), gb.get(g, [0, 0])
                extra = la[0] - lb[0]
                if extra > TRACE_ABS and la[0] > lb[0] * (1 + TRACE_REL):
                    got.append(
                        {
                            "ref": key[0],
                            "mode": key[1],
                            "input": key[2],
                            "level": level,
                            "group": g,
                            "lib_ms": la[0],
                            "fork_ms": lb[0],
                            "lib_n": la[1],
                            "fork_n": lb[1],
                            "extra_ms": round(extra, 3),
                            "total_ratio": round(a["wall_ms"] / b["wall_ms"], 3),
                        }
                    )
        got.sort(key=lambda f: -f["extra_ms"])
        flags += got
        short = ", ".join(f"{f['level'][0]}:{f['group'][:40]} +{f['extra_ms']:.2f}" for f in got[:3])
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {a['wall_ms']:.2f} / {b['wall_ms']:.2f} | {a['kernel_ms']:.2f} / "
            f"{b['kernel_ms']:.2f} | {a['gap_ms']:.2f} / {b['gap_ms']:.2f} | {a['launches']:.0f} / "
            f"{b['launches']:.0f} | {len(got)}{': ' + short if short else ''} |"
        )
    flags.sort(key=lambda f: -f["extra_ms"])
    print(f"\nTop {top} flagged groups (library > fork by > {TRACE_REL:.0%} and > {TRACE_ABS} ms per call):\n")
    print("| ref | mode | input | level | group | lib ms (n) | fork ms (n) | extra ms | total lib/fork |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in flags[:top]:
        print(
            f"| {f['ref']} | {f['mode']} | {f['input']} | {f['level']} | `{f['group'][:80]}` | {f['lib_ms']:.3f} "
            f"({f['lib_n']:g}) | {f['fork_ms']:.3f} ({f['fork_n']:g}) | {f['extra_ms']:.3f} | {f['total_ratio']:.3f} |"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--modes", nargs="*", default=list(MODES), choices=[*MODES, *NEW_MODES])
    p = sub.add_parser("run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--modes", nargs="*", default=list(MODES), choices=[*MODES, *NEW_MODES])
    p.add_argument("--sides", nargs="*", default=["lib", "fork"])
    p.add_argument("--changed-since", default="")
    p.add_argument("--prefix", default="", help="command prefix of each worker, e.g. a GPU lock with a timeout")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--forks", default="")
    p.add_argument("--force", action="store_true", help="measure again even if the code did not change")
    p.add_argument(
        "--save-engines",
        type=Path,
        help="keep timed TensorRT plans as DIR/<sha256>.engine (use --force to rerun cached rows)",
    )
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--no-core", action="store_true", help="skip the optional runner-only timing")
    p.add_argument(
        "--warm-start", action="store_true", help="compile: a second start on the filled caches (compile_warm_s)"
    )
    p.add_argument("--cache-dir", default="", help="compile: Inductor / Triton caches of an earlier cold run (kept)")
    p.add_argument(
        "--cold-from", default="", help="with --cache-dir: that cold run's jsonl (its compile_s is the cold time)"
    )
    p.add_argument("--trace-diff", action="store_true", help="kernel-group trace rows (one input) instead of timings")
    p.add_argument("--check", action="store_true")
    for name in ("check", "report"):
        sub.add_parser(name).add_argument("rows", type=Path)
    p = sub.add_parser("trace-diff")
    p.add_argument("rows", type=Path)
    p.add_argument("--top", type=int, default=20)
    p = sub.add_parser("export")
    p.add_argument("rows", type=Path)
    p.add_argument("--source", required=True, help="the results file the rows are documented in")
    p.add_argument("--command", default="", help="the command that measured them")
    sub.add_parser("static")
    sub.add_parser("worker").add_argument("spec")
    a = ap.parse_args()
    if a.cmd == "list":
        for j in jobs(a.only, a.modes):
            print(j["task"], j["ref"], j["mode"], " ".join(i["label"] for i in j["inputs"]))
        return 0
    if a.cmd == "worker":
        return worker(json.loads(a.spec))
    with contextlib.suppress(BrokenPipeError):
        return {
            "run": lambda: run(a),
            "check": lambda: check(a.rows),
            "report": lambda: report(a.rows),
            "static": static,
            "trace-diff": lambda: trace_diff(a.rows, a.top),
            "export": lambda: export(a.rows, a.source, a.command),
        }[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
