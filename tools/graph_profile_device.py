"""Eager vs CUDA-graph speed, memory and output parity of one model on this device (any task, the survey's inputs).

    python tools/graph_profile_device.py REF INPUT [--out rows.jsonl]      # INPUT as a survey row has it: 800x1344
    python tools/graph_profile_device.py REF INPUT --layout numpy-readonly  # also: numpy, pillow, bench (default)
    python tools/graph_profile_device.py rows.jsonl --emit "Jetson Orin Nano Super"   # APPROVED entries of winners

The profile of a new device: `tools/graph_profile.py` does detection on the measured desktop runtime; this runs the
speed survey's `bench_inputs` of any task. Protocol of `tools/speed_survey.py`: first call, 4 warm-ups, median of
5 synchronised calls, peak allocated + reserved after a reset. Both sides load as a user does (no options). The eager
side runs first with existing device profiles disabled. The graph side is admitted through
the real `linux_graph_defaults.allows` path, with the live workload key accepted for this process only. The row says
how many times a graph replayed (a runner without a graph cache runs eagerly either way), the key, the host
runtime + resources of an `APPROVED` entry, and the largest output difference (a graph replays the eager kernels:
expect 0).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import torch

import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs, synthetic_image
from fastforks._core.kernels import platform_manifest
from fastforks.shared import cuda_graphs

if TYPE_CHECKING:
    from fastforks._core.cards import ModelCard
    from fastforks._core.model import Model

sys.path.insert(0, str(Path(__file__).parent))
from speed_check import SWAPPED, VIEWS

WARMUP, RUNS = 4, 5


class _Admit(dict):
    """Every workload key is approved for every runtime (this process only); the keys asked for are kept."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[object] = []

    def get(self, key: object, default: object = None) -> object:  # noqa: ARG002 - dict signature
        self.asked.append(key)
        return _Everything()


class _Everything:
    def __contains__(self, _item: object) -> bool:
        return True


def _leaves(out: Any, prefix: str = "") -> dict[str, np.ndarray]:  # noqa: ANN401 - any task's result
    """The tensors / arrays of a result, by path."""
    if isinstance(out, torch.Tensor):
        t = out.detach().cpu()
        return {prefix: (t.float() if t.dtype == torch.bfloat16 else t).numpy()}
    if isinstance(out, np.ndarray):
        return {prefix: out}
    if isinstance(out, (int, float, bool)) and not isinstance(out, str):
        return {prefix: np.asarray(out)}
    if isinstance(out, dict):
        items = out.items()
    elif isinstance(out, (list, tuple)):
        items = enumerate(out)
    elif dataclasses.is_dataclass(out):
        items = ((f.name, getattr(out, f.name)) for f in dataclasses.fields(out))
    elif hasattr(out, "__dict__"):
        items = vars(out).items()
    else:
        return {}
    leaves: dict[str, np.ndarray] = {}
    for k, v in items:
        leaves |= _leaves(v, f"{prefix}.{k}")
    return leaves


def _diff(la: dict[str, np.ndarray], lb: dict[str, np.ndarray]) -> tuple[bool, float]:
    if not la or la.keys() != lb.keys() or any(la[k].shape != lb[k].shape or la[k].dtype != lb[k].dtype for k in la):
        return False, float("inf")
    if any(not np.isfinite(v).all() for leaves in (la, lb) for v in leaves.values()):
        return False, float("inf")
    same = all(np.array_equal(la[k], lb[k]) for k in la)
    diffs = [float(np.max(np.abs(la[k].astype(np.float64) - lb[k].astype(np.float64)))) for k in la if la[k].size]
    return same, max(diffs, default=0.0)


def _graphs(model: object) -> int:
    """Graphs held by the model's caches (found by walking its runner's attributes, two levels deep)."""
    seen: set[int] = set()
    count = 0

    def walk(obj: object, depth: int) -> None:
        nonlocal count
        if id(obj) in seen or depth > 4:  # noqa: PLR2004 - runner -> network -> captured module -> graphs -> cache
            return
        seen.add(id(obj))
        if isinstance(obj, cuda_graphs.GraphCache):
            count += len(obj.graphs)
            return
        if isinstance(obj, torch.nn.Module):
            for m in obj.modules():
                if m is not obj:
                    walk(m, depth + 1)
        for v in getattr(obj, "__dict__", {}).values():
            if isinstance(v, (cuda_graphs.GraphCache, cuda_graphs.SmallShapeGraphs, torch.nn.Module)) or hasattr(
                v, "__dict__"
            ):
                walk(v, depth + 1)

    walk(model._runner, 0)  # noqa: SLF001
    return count


def _side(ref: str, h: int, w: int, layout: str, admit: _Admit | None) -> dict[str, Any]:
    # Reprofiling a shipped size must still time a genuinely eager baseline. Scope the override
    # to this measurement so importing the tool does not instrument unrelated model calls.
    admitted = []
    allows = lgd.allows

    def recorded(model: Model, call: object = None) -> bool:
        admitted.append(ok := allows(model, call))
        return ok

    torch.manual_seed(0)
    with (
        patch.object(lgd, "APPROVED", {} if admit is None else admit),
        patch.object(lgd, "allows", recorded),
        cuda_graphs.count_replays() as replays,
    ):
        result = _measure(ref, h, w, layout)
    return result | {"admitted": any(admitted), "replays": replays[0]}


def _measure(ref: str, h: int, w: int, layout: str) -> dict[str, Any]:
    model = fastforks.load(ref, mode="kernels", device="cuda")
    if layout == "bench":
        args, kw = bench_inputs(model, BenchSize(h, w, VIEWS.get(ref, 8)))
    else:
        if model.card.task not in {"features", "classification", "detection"}:
            msg = "Host RGB profiles require a feature, classification or detection model"
            raise ValueError(msg)
        rgb = synthetic_image(h, w, torch.device("cpu"))[0].permute(1, 2, 0)
        image = (rgb * 255).round().byte().contiguous().numpy()
        if layout == "numpy-readonly":
            image.flags.writeable = False
        if layout == "pillow":
            from PIL import Image  # noqa: PLC0415 - only the Pillow trial needs it

            args, kw = (Image.fromarray(image),), {}
        else:
            args, kw = (image,), {}
    torch.cuda.synchronize()
    t = time.perf_counter()
    model(*args, **kw)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    for _ in range(WARMUP):
        model(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(RUNS):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(*args, **kw)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    out = model(*args, **kw)
    mb = 1 << 20
    row = {
        "ms": round(statistics.median(ts), 3),
        "ms_min": round(min(ts), 3),
        "first_call_s": round(first, 3),
        "peak_alloc_mb": torch.cuda.max_memory_allocated() // mb,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() // mb,
        "graphs_held": _graphs(model),
    }
    device = model._device  # noqa: SLF001
    resources = (tuple(sorted(model.backend.kernels)), model.backend.weights)
    return row | {"_out": out, "_runtime": lgd.host_runtime(device), "_resources": resources}


MIN_GAIN = 0.95  # a graph is admitted when its median is at most this fraction of the eager one


def _build_ids() -> dict[str, str]:
    """Each kernel library's current build id on this host (its platform manifest), by name."""
    ids = {}
    for m in Path(fastforks.__file__).parent.rglob("manifest.toml"):
        text = platform_manifest(m).read_text()
        name = re.search(r'^name = "([^"]+)"', text, re.MULTILINE)
        bid = re.search(r'^build_id = "([^"]+)"', text, re.MULTILINE)
        if name and bid:
            ids[name[1]] = bid[1]
    return ids


def _card_libs() -> dict[str, ModelCard]:
    """Each model's card as it is now, by model id (for its kernel libraries)."""
    from fastforks._core import registry  # noqa: PLC0415

    return {mid: card for task in registry.TASKS for mid, (card, _) in registry.cards(task).items()}


def _stale(row: dict[str, Any], ids: dict[str, str], libs: dict[str, ModelCard]) -> list[str]:
    """Why the row's entry would never match: rebuilt libraries' tags, libraries the card added (`+`) or dropped (`-`).

    A tag `name@build_id:target` is stale once its library was rebuilt.

    Tags of libraries without a manifest (cuDNN's `cudnn_hacc@cudnn90300`) follow the installed runtime.
    """
    have = {tag.split("@", 1)[0] for tag in row["resources"][0]}
    # The card's libraries on the measured target: `kernel_targets` can limit one to other GPUs.
    arch = next((tag.rsplit(":sm_", 1)[1] for tag in row["resources"][0] if ":sm_" in tag), None)
    card = libs.get(row["ref"])
    if card is None:
        want = have
    elif arch is None:
        want = set(card.kernel_libs)
    else:
        want = set(card.cuda_kernel_libs((int(arch[:-1]), int(arch[-1])), platform="linux"))
    stale = [f"+{n}" for n in sorted(want - have)] + [f"-{n}" for n in sorted(have - want)]
    for tag in row["resources"][0]:
        name, rest = tag.split("@", 1)
        if ":" not in rest:  # no `:target`: a runtime-versioned tag (cudnn_hacc@cudnn90300), not a build
            continue
        if name in ids and ids[name] != rest.split(":")[0]:
            stale.append(tag)
    return stale


def emit(path: str, device: str, accept: frozenset[str] = frozenset()) -> None:
    """Emit profiles with an eager baseline, replay, matching outputs and at least 5% lower median latency.

    Legacy measurements record graphs held instead of actual replay counts. For standard survey inputs,
    `accept` can name a REF@HxW that passed its goldens despite a finite numerical difference. Some runners
    select a different GEMM when graph replay is enabled. A stale kernel build requires a new measurement.
    """
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r]
    ids = _build_ids()
    libs = _card_libs()
    current = []
    for row in rows:
        if tags := _stale(row, ids, libs):
            print(f"stale: {row['ref']} {row['input']}: {', '.join(tags)}", file=sys.stderr)
        else:
            current.append(row)
    rows = current
    runtimes = {tuple(r["runtime"]) for r in rows}
    if len(runtimes) != 1:
        msg = f"rows from {len(runtimes)} host runtimes: {sorted(runtimes)}"
        raise SystemExit(msg)
    print(f"_TORCH_211_ORIN: _HostRuntime = {next(iter(runtimes))!r}")
    print("_ORIN_NANO: dict[MeasuredKey, tuple[tuple[object, ...], ...]] = {")
    for r in sorted(rows, key=lambda r: r["ref"]):
        e, g = r["eager"], r["graph"]
        accepted = r.get("layout", "bench") == "bench" and f"{r['ref']}@{r['input']}" in accept
        if not math.isfinite(r["max_abs_diff"]):
            continue
        if e["admitted"] or e.get("replays", 0) or not g.get("replays", g["graphs_held"]):
            continue
        if not ((r["identical"] or accepted) and g["admitted"] and g["ms"] <= MIN_GAIN * e["ms"]):
            continue
        kernels, weights = (tuple(v) for v in r["resources"])
        note = (
            f"{r['ref']} {r['input']} on {device} ({r['date']}). Deltas: {e['ms']:.3f} -> {g['ms']:.3f} ms "
            f"({e['ms'] / g['ms']:.2f}x), peak reserved {e['peak_reserved_mb']} -> {g['peak_reserved_mb']} MiB, "
            + ("bit-identical." if r["identical"] else f"max |diff| {r['max_abs_diff']:.3g} (dispatch), goldens pass.")
        )
        print(f"    # {note}")
        for key in r["keys"]:
            print(f"    {key}: _profiles(({kernels!r}, {weights!r}), _TORCH_211_ORIN),")
    print("}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("input", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--layout", choices=("bench", "numpy", "numpy-readonly", "pillow"), default="bench")
    ap.add_argument("--emit", metavar="DEVICE", help="REF is a rows file: print the APPROVED entries of its winners")
    ap.add_argument("--accept", nargs="*", default=[], help="--emit: REF@HxW winners whose goldens passed with graphs")
    a = ap.parse_args()
    if a.emit:
        emit(a.ref, a.emit, frozenset(a.accept))
        return
    h, w = (int(v) for v in a.input.split("x"))
    if a.ref in SWAPPED:
        h, w = w, h
    eager = _side(a.ref, h, w, a.layout, None)
    # Move the first output off the GPU before measuring the second peak.
    e_out = _leaves(eager.pop("_out"))
    torch.cuda.empty_cache()
    admit = _Admit()
    graph = _side(a.ref, h, w, a.layout, admit)
    g_out = _leaves(graph.pop("_out"))
    keys = list(dict.fromkeys(repr(k) for k in admit.asked if k is not None))
    identical, max_abs = _diff(e_out, g_out)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    row = {
        "ref": a.ref,
        "input": a.input,
        "layout": a.layout,
        "keys": keys,
        "runtime": list(graph.pop("_runtime")),
        "resources": [list(r) for r in graph.pop("_resources")],
        "eager": {k: v for k, v in eager.items() if not k.startswith("_")},
        "graph": graph,
        "identical": identical,
        "max_abs_diff": max_abs,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "commit": commit,
        "date": time.strftime("%Y-%m-%d"),
        "protocol": f"first call, {WARMUP} warm-up, peak reset, median of {RUNS}",
    }
    print(json.dumps(row))
    if a.out:
        with Path(a.out).open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
