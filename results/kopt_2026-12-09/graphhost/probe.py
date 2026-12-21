"""Graph on vs off for graph-pinned refs under the process's own host runtime (env set by the caller).

`on`: the shipped pins of each workload key are copied with this process's host runtime, so `allows` admits the same
(kernels, weights) profile here; every other admission check is unchanged. `off`: `allows` returns False (eager, as a
user whose host runtime matches no pin). Prints one JSON row per ref: per-request times of requests 1-15, steady
median (3 rounds x 7), peaks, replay/capture counts, and (on) the max abs diff to the `off` outputs of this config.
usage: probe.py CONFIG on|off REF[:LABEL] ...
"""

from __future__ import annotations

import dataclasses
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
COUNT = {"replay": 0, "capture": 0}
_replay, _capture_end = torch.cuda.CUDAGraph.replay, torch.cuda.CUDAGraph.capture_end


def _count_replay(self: torch.cuda.CUDAGraph) -> None:
    COUNT["replay"] += 1
    _replay(self)


def _count_capture(self: torch.cuda.CUDAGraph) -> None:
    COUNT["capture"] += 1
    _capture_end(self)


torch.cuda.CUDAGraph.replay, torch.cuda.CUDAGraph.capture_end = _count_replay, _count_capture

import importlib  # noqa: E402

import speed_check as sc  # noqa: E402

from fastforks._core import _measured_graphs as mg  # noqa: E402
from fastforks._core import linux_graph_defaults as lgd  # noqa: E402

CONFIG, MODE, REFS = sys.argv[1], sys.argv[2], sys.argv[3:]
OUT = Path(os.environ["TMPDIR"]) / "graphhost"
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
host = lgd.host_runtime(dev)
HOST_LEN = len(host)
ADMIT = {"true": 0, "false": 0}
_allows = lgd.allows


def allows(model: object, call: object = None) -> bool:
    ok = MODE == "on" and _allows(model, call)
    ADMIT["true" if ok else "false"] += 1
    return ok


lgd.allows = allows
pin_hosts: dict[str, set[tuple[object, ...]]] = {}
if MODE == "on":
    for key, profiles in list(mg.APPROVED.items()):
        pin_hosts.setdefault(key[0], set()).update(tuple(p[:HOST_LEN]) for p in profiles)
        mg.APPROVED[key] = (*profiles, *((*host, *p[HOST_LEN:]) for p in profiles))


def flat(x: object, out: list[np.ndarray]) -> list[np.ndarray]:
    if isinstance(x, torch.Tensor):
        out.append(x.detach().float().cpu().numpy())
    elif isinstance(x, np.ndarray):
        out.append(x.astype(np.float64, copy=False))
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            flat(getattr(x, f.name), out)
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            flat(x[k], out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            flat(v, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.append(np.asarray([x], np.float64))
    elif hasattr(x, "__dict__"):
        for k in sorted(vars(x)):
            if not k.startswith("_"):
                flat(vars(x)[k], out)
    return out


def sync() -> None:
    torch.cuda.synchronize()


for item in REFS:
    ref, _, label = item.partition(":")
    torch.manual_seed(0)
    spec = sc.jobs([ref], ["kernels"])[0]
    inp = next(i for i in spec["inputs"] if not label or i["label"] == label)
    for k in COUNT:
        COUNT[k] = 0
    ADMIT.update(true=0, false=0)
    t0 = time.perf_counter()
    m = importlib.import_module(f"fastforks.{spec['task']}").load(ref, mode="kernels", device="cuda")
    sync()
    load_s = time.perf_counter() - t0
    args, kw = sc.lib_inputs(m, spec["task"], ref, inp)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    req = []
    out = None
    for _ in range(15):
        sync()
        t = time.perf_counter()
        with torch.inference_mode():
            out = m(*args, **kw)
        sync()
        req.append(1e3 * (time.perf_counter() - t))
    rounds = []
    for _ in range(3):
        ts = []
        for _ in range(7):
            sync()
            t = time.perf_counter()
            with torch.inference_mode():
                out = m(*args, **kw)
            sync()
            ts.append(1e3 * (time.perf_counter() - t))
        rounds.append(statistics.median(ts))
    arrays = flat(out, [])
    f = OUT / f"{CONFIG}_{ref}.npz"
    diff = None
    if MODE == "off":
        np.savez(f, *arrays)
    elif f.exists():
        ref_arrays = list(np.load(f).values())
        if len(ref_arrays) == len(arrays) and all(a.shape == b.shape for a, b in zip(arrays, ref_arrays, strict=True)):
            diff = max((float(np.abs(a.astype(np.float64) - b).max()) if a.size else 0.0)
                       for a, b in zip(arrays, ref_arrays, strict=True))
        else:
            diff = "structure"
    row = {
        "config": CONFIG, "mode": MODE, "ref": ref, "input": inp["label"], "host": [str(v) for v in host],
        "pin_hosts": sorted({str(h[2:]) for h in pin_hosts.get(f"{ref}@1", ())}) if MODE == "on" else None,
        "admitted": dict(ADMIT), "captures": COUNT["capture"], "replays": COUNT["replay"],
        "load_s": round(load_s, 2), "req_ms": [round(v, 2) for v in req], "cum15_ms": round(sum(req), 1),
        "ms": round(statistics.median(rounds), 3), "ms_rounds": [round(v, 3) for v in rounds],
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
        "max_abs_diff_vs_off": diff, "outputs": len(arrays),
    }
    print(json.dumps(row), flush=True)
    del m, out, args, kw
    torch.cuda.empty_cache()
