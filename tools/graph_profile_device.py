"""Eager vs CUDA-graph speed, memory and output parity of one model on this device (any task, the survey's inputs).

    python tools/graph_profile_device.py REF INPUT [--out rows.jsonl]      # INPUT as a survey row has it: 800x1344
    python tools/graph_profile_device.py rows.jsonl --emit "Jetson Orin Nano Super"   # APPROVED entries of winners

The profile of a new device: `tools/graph_profile.py` does detection on the measured desktop runtime; this runs the
speed survey's `bench_inputs` of any task. Protocol of `tools/speed_survey.py`: first call, 4 warm-ups, median of
5 synchronised calls, peak allocated + reserved after a reset. Both sides load as a user does (no options). The eager
side runs first, on a host with no profile yet (its `admitted` must be false); the graph side is admitted through
the real `linux_graph_defaults.allows` path, with the live workload key accepted for this process only. The row says
whether a graph was captured at all (a runner without a graph cache runs eagerly either way), the key, the host
runtime + resources of an `APPROVED` entry, and the largest output difference (a graph replays the eager kernels:
expect 0).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.kernels import platform_manifest
from fastforks.shared import cuda_graphs

sys.path.insert(0, str(Path(__file__).parent))
from speed_check import SWAPPED, VIEWS

WARMUP, RUNS = 4, 5
_ADMITTED: list[bool] = []
_allows = lgd.allows


def _recorded(model: object, call: object = None) -> bool:
    _ADMITTED.append(ok := _allows(model, call))  # ty: ignore[invalid-argument-type]
    return ok


lgd.allows = _recorded  # every request's admission, as model.py asks for it


class _Admit(dict):
    """Every workload key is approved for every runtime (this process only); the keys asked for are kept."""

    asked: list[object]

    def get(self, key: object, default: object = None) -> object:  # noqa: ARG002 - dict signature
        self.asked.append(key)
        return _Everything()


class _Everything:
    def __contains__(self, _item: object) -> bool:
        return True


def _leaves(out: Any, prefix: str = "") -> dict[str, np.ndarray]:  # noqa: ANN401 - any task's result
    """The tensors / arrays of a result, by path."""
    if isinstance(out, torch.Tensor):
        return {prefix: out.detach().float().cpu().numpy()}
    if isinstance(out, np.ndarray):
        return {prefix: out.astype(np.float64)}
    if isinstance(out, (int, float, bool)) and not isinstance(out, str):
        return {prefix: np.asarray(out, dtype=np.float64)}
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


def _diff(a: Any, b: Any) -> tuple[bool, float]:  # noqa: ANN401
    la, lb = _leaves(a), _leaves(b)
    if la.keys() != lb.keys() or any(la[k].shape != lb[k].shape for k in la):
        return False, float("inf")
    same = all(np.array_equal(la[k], lb[k], equal_nan=True) for k in la)
    diffs = [float(np.nanmax(np.abs(la[k] - lb[k]))) for k in la if la[k].size]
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


def _side(ref: str, h: int, w: int) -> dict[str, Any]:
    _ADMITTED.clear()
    model = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(model, BenchSize(h, w, VIEWS.get(ref, 8)))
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
        "admitted": any(_ADMITTED),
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


def _card_libs() -> dict[str, set[str]]:
    """Each model's kernel libraries as its card lists them now, by model id."""
    from fastforks._core import registry  # noqa: PLC0415

    return {mid: set(card.kernel_libs) for task in registry.TASKS for mid, (card, _) in registry.cards(task).items()}


def _stale(row: dict[str, Any], ids: dict[str, str], libs: dict[str, set[str]]) -> list[str]:
    """Why the row's entry would never match: rebuilt libraries' tags, libraries the card added (`+`) or dropped (`-`).

    A tag `name@build_id:target` is stale once its library was rebuilt.

    Tags of libraries without a manifest (cuDNN's `cudnn_hacc@cudnn90300`) follow the installed runtime.
    """
    have = {tag.split("@", 1)[0] for tag in row["resources"][0]}
    want = libs.get(row["ref"], have)
    stale = [f"+{n}" for n in sorted(want - have)] + [f"-{n}" for n in sorted(have - want)]
    for tag in row["resources"][0]:
        name, rest = tag.split("@", 1)
        if ":" not in rest:  # no `:target`: a runtime-versioned tag (cudnn_hacc@cudnn90300), not a build
            continue
        if name in ids and ids[name] != rest.split(":")[0]:
            stale.append(tag)
    return stale


def emit(path: str, device: str, accept: frozenset[str] = frozenset()) -> None:
    """`_measured_graphs.py` entries of the winners in `path`: bit-identical outputs, a graph held, >= 5% faster.

    `accept` (`REF@HxW`) admits winners whose outputs differ from the graphs-off run, after their goldens passed with
    the graph: a runner may change its dispatch when graphs are allowed (`libnet`'s `graph_sized`: token GEMMs of at
    most `conv_ops.LIN_GRAPH_ROWS` rows on cuBLAS, eager first call and replays alike), so bits differ by design.
    Rows measured with a kernel build that is no longer the current one are left out and listed on stderr (re-run
    them: the batch skips only the pairs still in the file).
    """
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r]
    ids = _build_ids()
    libs = _card_libs()
    stale = {(r["ref"], r["input"]): _stale(r, ids, libs) for r in rows}
    for (ref, inp), tags in sorted(stale.items()):
        if tags:
            print(f"stale: {ref} {inp}: {', '.join(tags)}", file=sys.stderr)
    rows = [r for r in rows if not stale[r["ref"], r["input"]]]
    runtimes = {tuple(r["runtime"]) for r in rows}
    if len(runtimes) != 1:
        msg = f"rows from {len(runtimes)} host runtimes: {sorted(runtimes)}"
        raise SystemExit(msg)
    print(f"_TORCH_211_ORIN: _HostRuntime = {next(iter(runtimes))!r}")
    print("_ORIN_NANO: dict[MeasuredKey, tuple[tuple[object, ...], ...]] = {")
    for r in sorted(rows, key=lambda r: r["ref"]):
        e, g = r["eager"], r["graph"]
        accepted = f"{r['ref']}@{r['input']}" in accept
        if not ((r["identical"] or accepted) and g["graphs_held"] and g["admitted"] and g["ms"] <= MIN_GAIN * e["ms"]):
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
    ap.add_argument("--emit", metavar="DEVICE", help="REF is a rows file: print the APPROVED entries of its winners")
    ap.add_argument("--accept", nargs="*", default=[], help="--emit: REF@HxW winners whose goldens passed with graphs")
    a = ap.parse_args()
    if a.emit:
        emit(a.ref, a.emit, frozenset(a.accept))
        return
    h, w = (int(v) for v in a.input.split("x"))
    if a.ref in SWAPPED:
        h, w = w, h
    torch.manual_seed(0)
    eager = _side(a.ref, h, w)
    e_out = eager.pop("_out")
    torch.cuda.empty_cache()
    admit = _Admit()
    admit.asked = []
    lgd.APPROVED = admit  # ty: ignore[invalid-assignment] - this process only
    graph = _side(a.ref, h, w)
    g_out = graph.pop("_out")
    keys = list(dict.fromkeys(repr(k) for k in admit.asked if k is not None))
    identical, max_abs = _diff(e_out, g_out)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    row = {
        "ref": a.ref,
        "input": a.input,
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
