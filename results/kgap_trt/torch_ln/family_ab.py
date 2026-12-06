"""A/B of the general `torch_ln` hook per family: kernels mode on the bench input, as shipped vs `torch_ln.patch(runner)`
(what `_build` runs when the card lists `torch_ln`; vitmatte and the sam3 trunk: their `ln`), then as shipped again (`norm`
switched back to `F.layer_norm`). 3 warm-ups, peak over resident, median of 3 rounds x median of 5; max |diff| of every
output leaf.
usage: family_ab.py OUT.jsonl REF:HxW [REF:HxW ...]"""
import dataclasses
import json
import statistics
import subprocess
import sys
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import torch_ln

warnings.filterwarnings("ignore")
out = sys.argv[1]
root = fastforks.__file__.rsplit("/src/", 1)[0]
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
fast_norm, fast_ln = torch_ln.norm, torch_ln.layer_norm
hits = [0]


def counted(*a):
    hits[0] += 1
    return fast_ln(*a)


def plain(x, weight, bias, eps):
    return F.layer_norm(x, x.shape[-1:], weight, bias, eps)


def leaves(o, name="out"):
    if isinstance(o, torch.Tensor):
        yield name, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{name}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from leaves(v, f"{name}[{i}]")
    elif dataclasses.is_dataclass(o):
        for f in dataclasses.fields(o):
            yield from leaves(getattr(o, f.name), f"{name}.{f.name}")


def timeit(fn, rounds=3, reps=5):
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 3)


for spec in sys.argv[2:]:
    ref, size = spec.split(":")
    h, w = (int(v) for v in size.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    resident = torch.cuda.memory_allocated()
    args, kw = bench_inputs(m, BenchSize(h, w, 8))
    row = {"ref": ref, "input": size, "commit": commit, "gpu": torch.cuda.get_device_name(),
           "date": time.strftime("%Y-%m-%d %H:%M")}
    outs = {}
    with torch.inference_mode():
        for tag in ("before", "torch_ln", "before2"):
            if tag == "torch_ln":
                row["patched_modules"] = torch_ln.patch(m._runner)
                for obj in (m._runner, getattr(m._runner, "encoder", None)):  # vitmatte, sam3 trunk: `ln` at build
                    if getattr(obj, "ln", None) is torch_ln.reference:
                        obj.ln = lambda *a: torch_ln.norm(*a)
            torch_ln.norm = plain if tag == "before2" else fast_norm
            torch_ln.layer_norm = counted
            hits[0] = 0
            for _ in range(3):
                m(*args, **kw)
            torch.cuda.synchronize()
            row[f"{tag}_ln_calls"] = hits[0] // 3
            torch.cuda.reset_peak_memory_stats()
            outs[tag] = {k: v.float().clone() for k, v in leaves(m(*args, **kw))}
            torch.cuda.synchronize()
            row[f"{tag}_peak_mib"] = round((torch.cuda.max_memory_allocated() - resident) / 2**20, 1)
            row[f"{tag}_ms"] = timeit(lambda: m(*args, **kw))
    torch_ln.norm, torch_ln.layer_norm = fast_norm, fast_ln
    row["max_abs_diff"] = max(((outs["torch_ln"][k] - v).abs().max().item() for k, v in outs["before"].items()
                               if v.numel()), default=0.0)
    row["before_vs_before2"] = max(((outs["before2"][k] - v).abs().max().item() for k, v in outs["before"].items()
                                    if v.numel()), default=0.0)
    print(json.dumps(row), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps({**row, "command": f"bash results/kgap_trt/ocr_v5rec/env.sh lnab results/kgap_trt/torch_ln/family_ab.py {out} {spec}"}) + "\n")
    del m, outs
    torch.cuda.empty_cache()
