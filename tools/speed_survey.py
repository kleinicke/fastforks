"""Speed survey of a non-reference device (docs/data/devices.toml): rows for docs/data/speed/<slug>.jsonl.

    python tools/speed_survey.py detect [--mlx]                          # this machine's GPU as a devices.toml entry
    python tools/speed_survey.py list --device SLUG [--subset] [--only REF ...]       # the jobs, no torch
    python tools/speed_survey.py prepare --device SLUG [--subset]         # download weights + kernels, then check
    python tools/speed_survey.py run --device SLUG [--subset] [--only REF ...] [--modes portable kernels] [--force]

A survey is not a regression floor (docs/data/README.md, "Devices"): nothing here fails on a slow row. The models are
the refs of the reference floor (docs/data/speed.jsonl), each at its task's standard input (`speed_check.STANDARD`,
the inputs of the across-devices tables; multi-view: the floor's smallest) on the floor's scene where it exists
locally, so every survey row has a reference row of the same input beside it. Job order: first the cross-device
subset (`*` in `list`: one variant per family, the card's first variant the floor has), then the other variants;
`--subset` stops after the first part. Per ref, mode and dtype the card validates on the device's backend:

- cuda: portable in `portable_cuda_dtype`; kernels in `kernels_dtype` if the card has CUDA kernel libraries.
- rocm: as cuda (torch.cuda over HIP); kernels `unsupported` if one of the card's libraries has no build for AMD GPUs.
- mps: portable in every dtype of `portable_mps_dtypes` (none: one `unsupported` row); kernels in the card's MPS
  kernels dtype if it has Metal kernel libraries.
- cpu (Apple silicon's CPU cores): portable in float32; kernels `unsupported` (they need CUDA or Metal).
- mlx (`load(..., device="mlx")`, a device entry of its own beside the Mac's mps one: the same ref / mode / dtype
  exists on both, and the two columns side by side are the comparison): only the families with an MLX port, in every
  dtype of the card's `mlx_dtypes` of the mode (a port without MLX kernels: one `unsupported` kernels row).

A mode or dtype the card does not offer becomes an `unsupported` row, never a measurement. Each (ref, mode, dtype) runs
in a fresh process; a crash or timeout becomes a `failed` row, out of memory an `oom` row.

- cuda / rocm: the worker is tools/merge_check.py's (tools/speed_check.py's worker plus the golden step), so timing,
  memory (`torch-peak`) and startup fields are exactly those of the reference floor
  (`speed_check.PROTOCOL`).
- mlx: the mps worker and protocol (an MLX call returns host tensors, so every call is complete when it returns);
  memory `process-footprint`, MLX's buffer cache capped as in every MLX load. Rows record the `mlx` version.
  `first_call_s` is that of `load(...)` followed at once by the call: a load leaves Metal starting on background
  threads, so work in between would shorten the call. The inputs are therefore in memory before the load, saved by an
  unrecorded run right before (each MLX job runs twice). Torch is imported already (`outputs="torch"`): a program
  that imports it nowhere else pays that import (about 0.5 s) in its first call.
- mps: first call, MPS_WARMUP warm-up calls, median of MPS_RUNS synchronised calls; memory `process-footprint` (the
  process's lifetime peak physical footprint, `proc_pid_rusage`: model + activations in unified memory, what Activity
  Monitor shows as Memory). The MPS allocator is capped at the device's recommended working set
  (PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0, its default 1.7 lets a model allocate past physical memory into swap): a model
  that needs more is an `oom` row. Before each job a run waits (up to SWAP_WAIT_S) for MIN_FREE_GB free on the system
  disk (swap space), else stops.
- cpu: as mps (the same worker, footprint and disk wait), with CPU_WARMUP warm-up calls and CPU_RUNS timed calls
  (CPU_RUNS_SLOW when the first call takes over SLOW_S), PyTorch's default thread count (recorded as `threads`).

After the timing, the same loaded model runs its golden check (tests/test_golden.py::test_gpu): `golden` = `pass`,
`fail` or `skip` (needs FASTFORKS_GOLDEN_PATH), so a row says whether the mode computes the right result on this
device, not only how fast. `run` sets FASTFORKS_OFFLINE=1 (a missing weight or kernel file is a failed row, never a
download on rented time; `prepare` first, or `--online`) and records the driver, the CUDA / HIP version, the power
limit and the clocks. Rows are merged into the device's file: a row replaces the earlier row of the same ref / mode /
dtype / input; finished rows are skipped unless `--force`. The tool refuses to run on a machine whose GPU is not the
slug's `match`.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import _devices
import merge_rows
from speed_check import (
    PHOTOS,
    PROTOCOL,
    PROTOCOL_AMD,
    SCENES,
    STANDARD,
    SWAPPED,
    VIEWS,
    _commit,
    _photo,
    _px,
    floor_rows,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
MODES = ("portable", "kernels")
MPS_WARMUP, MPS_RUNS = 4, 5  # 4: kernels builds plans on the 1st call of a size and graphs on the 4th (bench.WARMUP)
MPS_PROTOCOL = f"first call, {MPS_WARMUP} warm-up, median of {MPS_RUNS} synchronised calls (tools/speed_survey.py)"
CPU_WARMUP, CPU_RUNS, CPU_RUNS_SLOW, SLOW_S = 1, 5, 2, 2.0  # minutes per call on big models: the protocol's minimum
CPU_PROTOCOL = (
    f"first call, {CPU_WARMUP} warm-up, median of {CPU_RUNS} calls ({CPU_RUNS_SLOW} when the first takes over"
    f" {SLOW_S:g} s; tools/speed_survey.py)"
)
LOCAL = ("mps", "mlx", "cpu")  # backends measured on this Mac by worker_local (unified memory, swap on the system disk)
SWAP_WAIT_S = 1800
# free system disk (GiB) before an MPS run: macOS swaps there; with ~5 GB free a big model froze the Mac
MIN_FREE_GB = float(os.environ.get("FASTFORKS_MIN_FREE_GB", "15"))
TIMEOUT_S = 1800
GOLDEN = "golden"  # merge_check's `input` of a golden row
# refs the survey measures although the reference floor has no row (no CUDA measurement yet); a floor row replaces these
NO_FLOOR = {
    "gem-x-body": ("pose", "1080x1920"),
    "nlf-l": ("pose", "1080x1920"),
    "sam-3d-body-dinov3-h": ("pose", "1080x1920"),
    **{
        f"totalsegmentator-{v}": ("volume", "200x200")
        for v in (
            "total-6mm",
            "v3-total",
            "v3-total-3mm",
            "v3-total-6mm",
            "v3-total-single",
            "v3-total-small",
            "v3-total-small-3mm",
        )
    },
    "bioclip": ("features", "224x224"),
    "deepforest-tree": ("detection", "800x1344"),
    "deepforest-bird": ("detection", "800x1344"),
    "bioclip-2": ("features", "224x224"),
    **dict.fromkeys(("tatr-detection", "tatr-structure", "tatr-structure-v1.1"), ("detection", "800x1344")),
}  # ref -> (task, standard input)
_DROP = ("side", "files", "cold", "first_call_cold", "fork_key", "golden_ref", "input_kind", "fails")
_ENV_KEYS = (
    "gpu", "cpu", "gpu_cores", "arch", "os", "torch", "mlx", "cuda", "hip", "driver", "power_limit", "clocks",
    "throttle_reasons",
)  # fmt: skip


def _device(slug: str) -> _devices.Device:
    dev = next((d for d in _devices.devices() if d.slug == slug), None)
    if dev is None or dev.reference:
        known = [d.slug for d in _devices.devices() if not d.reference]
        msg = f"{slug!r} is not a survey device of docs/data/devices.toml (survey devices: {known}); see `detect`"
        raise SystemExit(msg)
    return dev


# Jobs (no torch).
def _std_inputs() -> dict[str, dict[str, str]]:
    """Per ref {"task", "label", "scene"}: the floor row of the task's standard input, else the ref's smallest."""
    by_ref: dict[str, list[dict[str, str]]] = {}
    for r in floor_rows():
        if r["mode"] in MODES:
            by_ref.setdefault(r["ref"], []).append(
                {"task": r["task"], "label": r["input"], "scene": r.get("scene", "")}
            )
    extra = {ref: {"task": task, "label": label, "scene": "synthetic"} for ref, (task, label) in NO_FLOOR.items()}
    return extra | {
        ref: min(c, key=lambda i: (i["label"] != STANDARD.get(i["task"]), _px(i["label"]))) for ref, c in by_ref.items()
    }


def _cards() -> dict[str, tuple[Any, int]]:
    """Model id -> (card, index of the variant in its card)."""
    from fastforks._core import registry  # noqa: PLC0415

    out: dict[str, tuple[Any, int]] = {}
    for task in registry.TASKS:
        for card, _ in registry.cards(task).values():
            out |= {v.id: (card, n) for n, v in enumerate(card.variants)}
    return out


def plan(
    dev: _devices.Device, only: Iterable[str] = (), modes: Iterable[str] = MODES, *, subset: bool = False
) -> list[dict[str, Any]]:
    """The survey's jobs, cross-device subset first: one per (ref, mode, dtype), `skip` = why it is `unsupported`."""
    only, want = set(only), [m for m in MODES if m in set(modes)]
    only_dtype = os.environ.get("FF_SURVEY_DTYPE", "")  # sweeps: one dtype of every mode
    cards, inputs = _cards(), _std_inputs()
    first: dict[str, str] = {}  # family -> its cross-device ref: the card's first variant the floor has
    for ref in sorted(inputs, key=lambda r: (cards[r.split("@")[0]][1], r)):
        first.setdefault(cards[ref.split("@")[0]][0].family, ref)
    picked = set(first.values())
    refs = sorted(picked) + ([] if subset else sorted(set(inputs) - picked))
    out = []
    for ref in refs:
        if only and ref not in only:
            continue
        inp, card = inputs[ref], cards[ref.split("@")[0]][0]
        if dev.backend == "mlx" and not card.portable_mlx_dtypes:
            continue  # no MLX port: no row (a port is the exception; the mps entry of the Mac has the family)
        base = {"ref": ref, "task": inp["task"], "input": inp["label"], "scene": inp["scene"], "cross": ref in picked}
        for mode in want:
            out += [
                {**base, "mode": mode, "dtype": d, "skip": why}
                for d, why in _dtypes(card, mode, dev.backend)
                if not only_dtype or d == only_dtype
            ]
    return out


def _dtypes(card: Any, mode: str, backend: str) -> list[tuple[str, str]]:  # noqa: ANN401, PLR0911 - a ModelCard; one return per case
    """(dtype, reason it is not measured) of a card's mode on a backend; empty reason = measure it."""
    if mode not in card.modes:
        return [("float32", f"the card has no {mode} mode")]
    if backend == "mlx":
        have = card.mlx_dtypes(mode)
        return [(d, "") for d in have] or [("float32", f"the MLX port has no {mode} mode (card mlx_dtypes)")]
    if mode == "portable":
        if backend == "cpu":
            return [("float32", "")]
        if backend != "mps":
            return [(card.portable_cuda_dtype, "")]
        if not card.portable_mps_dtypes:
            return [("float32", "the family is not validated on MPS (card mps_dtypes)")]
        return [(d, "") for d in card.portable_mps_dtypes]
    if backend == "cpu":
        return [(card.kernels_dtype, "the kernel libraries need CUDA or Metal")]
    if backend == "mps":
        why = "" if card.mps_kernel_libs else "no Metal kernels for this family (card mps_kernels)"
        return [(card.mps_kernels_dtype or card.kernels_dtype, why)]
    if backend == "rocm":
        kernels = ROOT / "src" / "fastforks" / "kernels"
        absent = [n for n in card.kernel_libs if (kernels / n / "build.toml").is_file()]
        absent = [n for n in absent if not (kernels / n / "manifest.hip.toml").is_file()]
        return [(card.kernels_dtype, f"no build for AMD GPUs: {', '.join(absent)}" if absent else "")]
    return [(card.kernels_dtype, "" if card.kernel_libs else "the card has no CUDA kernel libraries")]


# MPS / MLX / CPU worker: imports torch lazily. (cuda / rocm run tools/merge_check.py's worker.)
def _footprint_peak() -> int:
    """Lifetime peak physical footprint of this process in bytes (macOS `proc_pid_rusage`, RUSAGE_INFO_V4)."""
    buf = (ctypes.c_uint64 * 64)()  # rusage_info_v4: 16-byte uuid, then uint64 fields
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) != 0:
        msg = "proc_pid_rusage failed"
        raise OSError(msg)
    return int(buf[2 + 28])  # ri_lifetime_max_phys_footprint: the 29th uint64 after the uuid (two uint64 words)


def _image(path: Path, device: str) -> Any:  # noqa: ANN401 - torch tensor
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).to(device)


def _inputs(model: Any, job: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any], str]:  # noqa: ANN401
    """Call arguments of the job: the floor's real scene where it exists locally, else the synthetic bench inputs."""
    from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415

    h, w = (int(v) for v in job["input"].split("x")[-2:])  # "VxHxW" (views, height, width) or "HxW"
    if job["ref"] in SWAPPED:
        h, w = w, h
    args, kw = bench_inputs(model, BenchSize(h, w, VIEWS.get(job["ref"], 8)))
    host = str(model._device)  # noqa: SLF001 - mps or cpu; on MLX the images stay on the CPU
    photo = next((p for k, p in PHOTOS.items() if job["scene"].startswith(k)), None)
    if photo is not None and photo.exists():
        return (_photo(photo, h, w, host),), kw, job["scene"]  # as speed_check.lib_inputs
    scene = next((p for k, p in SCENES.items() if job["scene"].startswith(k)), None)
    if scene is None or not scene.exists():
        return args, kw, "synthetic"
    right = Path(str(scene).replace("image_2", "image_3").replace("im0", "im1"))
    images = (_image(scene, host), _image(right, host)) if job["task"] == "stereo" else (_image(scene, host),)
    return images, kw, job["scene"]


def _second_shape(model: Any, job: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """`second_shape_s`: the first call at a second input size (3/4 of the job's, synthetic), `second_shape_input`.

    An MLX graph is built per input shape, so this is what a new image size costs once the model runs; {} when the call
    fails (a model with a fixed input size, too little memory). Not a timing of the table: one call, never warm.
    """
    import torch  # noqa: PLC0415

    from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415

    h, w = (max(64, int(v) * 3 // 4 // 32 * 32) for v in job["input"].split("x")[-2:])
    if job["ref"] in SWAPPED:
        h, w = w, h
    try:
        args, kw = bench_inputs(model, BenchSize(h, w, VIEWS.get(job["ref"], 8)))
        sync = torch.mps.synchronize if job["device"] == "mps" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            model(*args, **kw)
        sync()
    except Exception:  # noqa: BLE001 - optional field
        return {}
    return {"second_shape_s": round(time.perf_counter() - t0, 3), "second_shape_input": f"{h}x{w}"}


def _time_local(call: Callable[[], Any], device: str) -> dict[str, Any]:
    """First call, warm-up, median of the timed calls: MPS_* on mps and mlx, CPU_* on cpu.

    Only mps synchronises: an MLX call returns host tensors, so it is complete when it returns.
    """
    import torch  # noqa: PLC0415

    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    call()
    sync()
    first = time.perf_counter() - t0
    warmup, runs = (
        (MPS_WARMUP, MPS_RUNS) if device != "cpu" else (CPU_WARMUP, CPU_RUNS if first <= SLOW_S else CPU_RUNS_SLOW)
    )
    for _ in range(warmup):
        call()
    ts = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        call()
        sync()
        ts.append(1e3 * (time.perf_counter() - t0))
    ms = statistics.median(ts)
    return {"ms": round(ms, 3), "ms_min": round(min(ts), 3), "runs": runs, "first_call_s": round(first, 3)}


def _saved_inputs(torch: Any, path: str) -> tuple[Any, ...] | None:  # noqa: ANN401
    """The (args, kwargs, scene) the unrecorded run wrote to `path`, or None."""
    if not path or not Path(path).is_file():
        return None
    return torch.load(path, weights_only=False)  # this tool's own temporary file


def worker_local(spec: dict[str, Any]) -> int:
    """One (ref, mode, dtype) on spec["device"] (mps, mlx or cpu): a speed row, then a golden row, into spec["out"]."""
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")  # before torch: no allocation past the working set
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "1.0")  # must not exceed the high ratio (default 1.4)
    os.environ["FASTFORKS_MLX"] = "0"  # mps rows measure PyTorch MPS, not the MLX port that load() may route to
    import torch  # noqa: PLC0415

    import gpu_lock  # noqa: PLC0415 - tools/ is this script's directory
    import merge_check  # noqa: PLC0415 - its golden step

    with gpu_lock.session(f"speed_survey {spec['ref']} {spec['device']}"):
        return _worker_local(spec, torch, merge_check, gpu_lock)


def _worker_local(spec: dict[str, Any], torch: Any, merge_check: Any, gpu_lock: Any) -> int:  # noqa: ANN401
    """`worker_local` in the GPU lock's session: exclusive (`--timed`) from the load to the last timed call."""
    torch.manual_seed(0)
    out = Path(spec["out"])
    common: dict[str, Any] = {"ref": spec["ref"], "task": spec["task"], "mode": spec["mode"], "input": spec["input"]}
    m = None
    timed = contextlib.ExitStack()  # the exclusive lock until the speed row is done, not over the golden step
    try:
        task = __import__(f"fastforks.{spec['task']}", fromlist=["load"])
        path = spec.get("inputs_file", "")
        saved = _saved_inputs(torch, path)
        # A full collection with torch imported takes about 30 ms, and where one falls inside the load depends on
        # unrelated allocations (this file run as a script or imported): beside the MLX warm-up threads it made the
        # first call 20 ms shorter. Collect now, so that none falls there.
        gc.collect()
        timed.enter_context(gpu_lock.timed())
        t0 = time.perf_counter()
        m = model = task.load(spec["ref"], mode=spec["mode"], device=spec["device"], dtype=spec["dtype"])
        if spec["device"] == "mps":
            torch.mps.synchronize()
        common["load_s"] = round(time.perf_counter() - t0, 2)
        load_peak = _footprint_peak()
        common["backend"] = {"mode": m.backend.mode, "dtype": str(m.backend.dtype), "kernels": list(m.backend.kernels)}
        args, kw, scene = saved or _inputs(m, spec)
        if path and saved is None:
            torch.save((args, kw, scene), path)

        def call() -> Any:  # noqa: ANN401
            with torch.inference_mode():
                return model(*args, **kw)

        row = {**common, "scene": scene, **_time_local(call, spec["device"])}
        row["peak_footprint_mb"] = round(_footprint_peak() / 2**20)
        row["load_peak_footprint_mb"] = round(load_peak / 2**20)
        row |= _second_shape(model, spec)  # after the peak: a cold call at another size never raises the recorded peak
        if spec["device"] == "cpu":
            row["threads"] = torch.get_num_threads()
    except Exception as e:  # noqa: BLE001 - recorded as a failed / oom row
        row = {**common, "error": " ".join(f"{type(e).__name__}: {e}".split())[:600]}
    finally:
        timed.close()
    merge_check.speed_check()._append(out, row)  # noqa: SLF001 - the row writer of the floor's worker
    if m is not None and "ms" in row:
        # Only the golden step may hold the model: a golden with load options reloads it, and the timed copy must be
        # freed first (lingbot-map fp32 on MPS: two copies of 4.4 GB of weights ran out of memory).
        held = [m]
        m = model = None
        del args, kw
        merge_check.golden_step(held.pop(), spec, common, [], out)
    m = None  # the golden step dropped its own reference
    gc.collect()
    return 0


# Orchestration: no torch in this process (no GPU context beside the workers).
def _nvidia_smi() -> dict[str, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    q = "driver_version,power.limit,clocks.max.sm,clocks.applications.graphics,clocks_throttle_reasons.active"
    s = subprocess.run([smi, f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, check=False)
    if s.returncode != 0 or not s.stdout.strip():
        return {}
    drv, power, max_sm, app, throttle = (v.strip() for v in [*s.stdout.splitlines()[0].split(","), "", "", ""][:5])
    return {
        "driver": drv,
        "power_limit": power,
        "clocks": f"max SM {max_sm}, applications {app}",
        "throttle_reasons": throttle,
    }


def _probe(backend: str) -> dict[str, Any]:
    """Name, memory and software of this machine's GPU: what rows record and `match` is checked against."""
    if backend in LOCAL:
        r = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], capture_output=True, text=True, check=False
        )
        name, mem = [*r.stdout.splitlines(), "", ""][:2]
        sp = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, check=False
        )
        gpus = json.loads(sp.stdout or "{}").get("SPDisplaysDataType", [{}]) if sp.returncode == 0 else [{}]
        os_ver = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True, check=False).stdout
        info = {  # the chip name hides the GPU core count (an M1 Pro has 14 or 16): recorded beside it
            "gpu": name.strip(),
            "gpu_cores": gpus[0].get("sppci_cores"),
            "os": f"macOS {os_ver.strip()}" if os_ver.strip() else None,
            "memory_gb": round(int(mem or 0) / 2**30),
            "torch": importlib.metadata.version("torch"),
        }
        if backend == "mlx":
            with contextlib.suppress(importlib.metadata.PackageNotFoundError):  # absent: the rows fail and say so
                info["mlx"] = importlib.metadata.version("mlx")
        return {k: v for k, v in info.items() if v not in (None, "")}
    code = (
        "import json, torch; p = torch.cuda.get_device_properties(0); print(json.dumps({'gpu': p.name,"
        " 'memory_gb': round(p.total_memory / 2**30), 'torch': torch.__version__, 'cuda': torch.version.cuda,"
        " 'hip': torch.version.hip, 'arch': f'sm_{p.major}{p.minor}'}))"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    info = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {"gpu": ""}
    if info.get("hip"):  # rented cards sit in different PCs, whose processor bounds the small models
        cpuinfo = Path("/proc/cpuinfo")
        names = re.findall(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE) if cpuinfo.is_file() else []
        info["cpu"] = names[0].strip() if names else None
    else:
        info |= _nvidia_smi()
    return {k: v for k, v in info.items() if v not in (None, "")}


def _backend_now() -> str:
    if sys.platform == "darwin":
        if platform.machine() != "arm64":
            msg = "an MPS survey needs Apple silicon (this Mac is Intel); nothing measured"
            raise SystemExit(msg)
        return "mps"
    r = subprocess.run(
        [sys.executable, "-c", "import torch; print('rocm' if torch.version.hip else 'cuda')"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip() or "cuda"


def detect(a: argparse.Namespace) -> int:
    """Print this machine's GPU as a devices.toml entry to paste (slug: model + memory; edit as you like).

    `--mlx` (a Mac): the entry of its MLX survey instead (backend `mlx`, `-mlx` in the slug and `(MLX)` in the name).
    """
    backend = _backend_now()
    if a.mlx and backend != "mps":
        msg = "--mlx: MLX runs on Apple silicon only"
        raise SystemExit(msg)
    backend = "mlx" if a.mlx else backend
    info = _probe(backend)
    if not info.get("gpu"):
        msg = "no GPU found (torch.cuda / sysctl)"
        raise SystemExit(msg)
    base, mem = re.sub(r"^(nvidia( geforce)?|amd( radeon)?) ", "", info["gpu"].lower()), info.get("memory_gb", 0)
    base = f"{base} mlx" if a.mlx else base
    slug = re.sub(r"[^a-z0-9]+", "-", base if re.search(rf"{mem}\s*gb", base) else f"{base} {mem}gb").strip("-")
    sw = ", ".join(f"{k} {info[k]}" for k in ("torch", "mlx", "cuda", "hip", "driver") if info.get(k))
    name = f"{info['gpu']} (MLX)" if a.mlx else info["gpu"]
    print(f'[{slug}]\nname = "{name}"\nbackend = "{backend}"\nmatch = "{info["gpu"]}"')
    cores = f"{info['gpu_cores']}-core GPU" if info.get("gpu_cores") else ""
    details = ", ".join(filter(None, [info.get("arch"), cores, info.get("os")]))
    print(f'memory = "{mem} GB"\ndetails = "{details}"\nsoftware = "{sw}"')
    return 0


def _status(error: str) -> str:
    low = error.lower()
    # MPS: "Invalid buffer size: N GiB" is one allocation above the device's maximum buffer length; MLX: a Metal command
    # buffer without memory is "Insufficient Memory"
    # Jetson (Tegra has no NVML): an allocation that does not fit trips the allocator's NVML query instead of raising
    # OutOfMemoryError
    oom = (
        "out of memory",
        "outofmemoryerror",
        "invalid buffer size",
        "insufficient memory",
        "nvml_success == r internal assert",
    )
    return "oom" if any(s in low for s in oom) else "failed"


def _row(
    dev: _devices.Device, job: dict[str, Any], common: dict[str, Any], got: list[dict[str, Any]]
) -> dict[str, Any]:
    """The survey row of one job from its worker rows (speed row, golden row), or of a skip / crash."""
    speed = next((r for r in got if r.get("input") != GOLDEN), {})
    gold = next((r for r in got if r.get("input") == GOLDEN), {})
    row = {**common, **{k: v for k, v in speed.items() if k not in _DROP}}
    row |= {"device": dev.slug, "ref": job["ref"], "task": job["task"], "mode": job["mode"], "input": job["input"]}
    row["scene"] = speed.get("scene") or "synthetic"
    row["dtype"] = str((speed.get("backend") or {}).get("dtype", "")).removeprefix("torch.") or job["dtype"]
    if job["skip"]:
        row |= {"status": "unsupported", "note": job["skip"]}
    elif isinstance(speed.get("ms"), int | float) and not speed.get("error"):
        row |= {"status": "ok", "memory_kind": "process-footprint" if dev.backend in LOCAL else "torch-peak"}
    else:
        error = str(speed.get("error") or speed.get("fails") or "no row from the worker")
        row = {k: v for k, v in row.items() if k != "ms"} | {"status": _status(error), "error": error[:600]}
    if gold:
        row["golden"] = gold.get("golden", "fail")
        row |= {k: gold[k] for k in ("golden_mean", "golden_p99", "golden_msg", "golden_s") if k in gold}
        if gold.get("error"):
            row["golden_error"] = str(gold["error"])[:600]
    return row


def _merge(dev: _devices.Device, new: dict[str, Any]) -> None:
    """Write `new` into the device's file, replacing the row of the same ref / mode / dtype / input."""
    path = merge_rows.fragment(dev.data)  # FASTFORKS_ROWS_AGENT: the agent's fragment of the shared file
    path.parent.mkdir(parents=True, exist_ok=True)
    key = (new["ref"], new["mode"], new["dtype"], new["input"])
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()] if path.is_file() else []
    rows = [r for r in rows if (r["ref"], r["mode"], r["dtype"], r["input"]) != key] + [new]
    rows.sort(key=lambda r: (r["task"], r["ref"], _devices.MODES.index(r["mode"]), r["dtype"], r["input"]))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _worker_cmd(dev: _devices.Device, job: dict[str, Any], out: Path, commit: str) -> list[str]:
    if dev.backend in LOCAL:
        spec = {**job, "out": str(out), "device": dev.backend}
        return [sys.executable, str(TOOLS / "speed_survey.py"), "worker", json.dumps(spec)]
    spec = {  # tools/speed_check.py's worker spec with one input; merge_check's worker adds the golden step
        "ref": job["ref"],
        "task": job["task"],
        "mode": job["mode"],
        "inputs": [{"label": job["input"], "scene": job["scene"]}],
        "side": "lib",
        "out": str(out),
        "commit": commit,
        "forks": "",
        "fork_key": "",
        "no_profile": True,
        "trace": False,
    }
    return [sys.executable, str(TOOLS / "merge_check.py"), "worker", json.dumps(spec)]


def _env(*, online: bool) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    env.setdefault("FASTFORKS_NONCOMMERCIAL", "1")  # as tests/conftest.py and merge_check: the floor has such weights
    if online:
        env.pop("FASTFORKS_OFFLINE", None)
    else:
        env["FASTFORKS_OFFLINE"] = "1"
    return env


def _check_machine(dev: _devices.Device) -> dict[str, Any]:
    info = _probe(dev.backend)
    gpu = info.get("gpu", "")
    if (gpu != dev.match) if dev.backend in LOCAL else (dev.match not in gpu):  # "Apple M1" must not match an M1 Pro
        msg = f"this machine's GPU is {info.get('gpu')!r}, not {dev.match!r} ({dev.slug}); nothing measured"
        raise SystemExit(msg)
    free = shutil.disk_usage("/").free / 2**30
    if dev.backend in LOCAL and free < MIN_FREE_GB:
        msg = f"{free:.0f} GB free on the system disk, {MIN_FREE_GB:g} needed (FASTFORKS_MIN_FREE_GB)"
        raise SystemExit(msg)
    return info


def _reason(stderr: str) -> str:
    """The last 60 words; of an abort in C++ code those that start with its message, not the stack frames behind it."""
    head, _, message = stderr.rpartition("what():")
    return " ".join(message.split()[:60] if head else stderr.split()[-60:])


def _measure(
    dev: _devices.Device, job: dict[str, Any], env: dict[str, str], commit: str, timeout: float
) -> list[dict[str, Any]]:
    """The worker rows of one job (in a fresh process); a crash or timeout: one error row.

    `FF_SURVEY_PRIME=1` runs the job once unrecorded right before: on Apple the first call then reads the shaders from
    the Metal cache (a normal launch) instead of compiling them, which other jobs' runs can evict within seconds.
    MLX jobs always do: that run saves the inputs the recorded one has in memory before it loads the model.
    """
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "rows.jsonl"
        if dev.backend == "mlx":
            job = {**job, "inputs_file": str(Path(tmp) / "inputs.pt")}
        if dev.backend == "mlx" or os.environ.get("FF_SURVEY_PRIME"):
            prime = _worker_cmd(dev, job, Path(tmp) / "prime.jsonl", commit)
            with contextlib.suppress(subprocess.TimeoutExpired):
                subprocess.run(prime, env=env, timeout=timeout, check=False, capture_output=True)
        try:
            r = subprocess.run(
                _worker_cmd(dev, job, out, commit),
                env=env,
                timeout=timeout,
                check=False,
                capture_output=True,
                text=True,
            )
            tail = f"rc={r.returncode}: " + _reason(r.stderr)
            # a memory watchdog outside the tool that kills a worker says why in this file: the row's error, once
            note = Path(os.environ.get("FASTFORKS_KILL_NOTE") or Path(tmp) / "none")
            if r.returncode == -signal.SIGKILL and note.is_file():
                tail = f"rc={r.returncode}: " + note.read_text(encoding="utf-8").strip()
                note.unlink()
        except subprocess.TimeoutExpired:
            tail = f"timeout after {timeout:g} s"
        got = (
            [json.loads(s) for s in out.read_text(encoding="utf-8").splitlines() if s.strip()] if out.is_file() else []
        )
    if not any(g.get("input") != GOLDEN for g in got):
        return [{"error": f"worker {tail}"}]
    if dev.backend not in LOCAL and not any(g.get("input") == GOLDEN or g.get("error") for g in got):
        got.append({"input": GOLDEN, "golden": "fail", "error": f"golden: no result, worker {tail}"})
    return got


def _disk_ok() -> bool:
    """MIN_FREE_GB free on the system disk, waiting up to SWAP_WAIT_S for swap to shrink after a big model."""
    t0 = time.monotonic()
    while (free := shutil.disk_usage("/").free / 2**30) < MIN_FREE_GB:
        if time.monotonic() - t0 > SWAP_WAIT_S:
            msg = f"stopped: {free:.0f} GB free on the system disk, {MIN_FREE_GB:g} needed (FASTFORKS_MIN_FREE_GB)"
            print(msg, file=sys.stderr)
            return False
        time.sleep(30)
    return True


def run(a: argparse.Namespace) -> int:
    dev = _device(a.device)
    info = _check_machine(dev)
    if not os.environ.get("FASTFORKS_GOLDEN_PATH"):
        print("FASTFORKS_GOLDEN_PATH is not set: every golden check will be `skip`", file=sys.stderr)
    done = {(r["ref"], r["mode"], r["dtype"], r["input"]) for r in _devices.survey_rows(dev)}
    env, commit = _env(online=a.online), os.environ.get("FASTFORKS_COMMIT") or _commit()  # no .git: modal_survey
    common = {k: info[k] for k in _ENV_KEYS if k in info}
    common |= {"date": time.strftime("%F"), "commit": commit, "protocol_id": "warm-median"}
    common["protocol"] = {"mps": MPS_PROTOCOL, "mlx": MPS_PROTOCOL, "cpu": CPU_PROTOCOL}.get(dev.backend)
    common["protocol"] = common["protocol"] or (PROTOCOL_AMD if "hip" in common else PROTOCOL)
    todo = plan(dev, a.only, a.modes, subset=a.subset)
    for n, job in enumerate(todo, 1):
        if not a.force and (job["ref"], job["mode"], job["dtype"], job["input"]) in done:
            continue
        if dev.backend in LOCAL and not _disk_ok():
            return 1
        print(
            f"== [{n}/{len(todo)}] {job['ref']} {job['mode']} {job['dtype']} {job['input']} {time.strftime('%T')}",
            flush=True,
        )
        got = [] if job["skip"] else _measure(dev, job, env, commit, a.timeout)
        row = _row(dev, job, common, got)
        _merge(dev, row)
        print(
            "  ",
            json.dumps({k: row[k] for k in ("status", "ms", "golden", "note", "error") if row.get(k)})[:300],
            flush=True,
        )
    _devices.survey_rows(dev)  # the written file passes gen_docs' schema check
    return 0


def prepare(a: argparse.Namespace) -> int:
    """Weights (and on cuda the kernel binaries for this GPU) of the jobs into the cache, then `--check` them."""
    dev = _device(a.device)
    refs = sorted({j["ref"] for j in plan(dev, a.only, subset=a.subset) if not j["skip"]})
    env = _env(online=True)
    cli = [sys.executable, "-m", "fastforks", "download", *refs, *(["--kernels"] if dev.backend == "cuda" else [])]
    return (
        subprocess.run(cli, env=env, check=False).returncode
        or subprocess.run([*cli, "--check"], env=env, check=False).returncode
    )


def list_jobs(a: argparse.Namespace) -> int:
    for j in plan(_device(a.device), a.only, a.modes, subset=a.subset):
        why = f"unsupported: {j['skip']}" if j["skip"] else ""
        print(f"{'*' if j['cross'] else ' '} {j['ref']:40} {j['mode']:9} {j['dtype']:9} {j['input']:10} {why}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("detect").add_argument("--mlx", action="store_true", help="a Mac's MLX survey entry")
    for name in ("list", "prepare", "run"):
        p = sub.add_parser(name)
        p.add_argument("--device", required=True, help="survey slug of docs/data/devices.toml")
        p.add_argument("--only", nargs="*", default=[], metavar="REF")
        p.add_argument("--subset", action="store_true", help="only the cross-device subset (one variant per family)")
        p.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
        if name == "run":
            p.add_argument("--force", action="store_true", help="re-measure rows already in the file")
            p.add_argument("--online", action="store_true", help="allow downloads (default: FASTFORKS_OFFLINE=1)")
            p.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds per (ref, mode, dtype)")
    sub.add_parser("worker").add_argument("spec")
    a = ap.parse_args()
    if a.cmd == "worker":
        return worker_local(json.loads(a.spec))
    with contextlib.suppress(BrokenPipeError):
        return {"detect": detect, "list": list_jobs, "prepare": prepare, "run": run}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
