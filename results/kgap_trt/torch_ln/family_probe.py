"""Upper bound of `torch_ln` per family: kernels mode on the bench input with every fp16 last-dim `F.layer_norm` routed
through `torch_ln.norm` (a process-wide patch of `F.layer_norm`, probe only) vs as shipped. 3 warm-ups, peak over
resident, median of 3 rounds x median of 5; order before, patched, before again; max |diff| of every output leaf.
usage: family_probe.py OUT.jsonl REF:HxW [REF:HxW ...]"""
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
orig = F.layer_norm
hits = [0]


def patched(x, shape, weight=None, bias=None, eps=1e-5):
    if len(shape) == 1 and x.ndim and shape[0] == x.shape[-1] and torch_ln.supported(x, weight, bias):
        hits[0] += 1
        return torch_ln.layer_norm(x, weight, bias, eps)
    return orig(x, shape, weight, bias, eps)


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
            F.layer_norm = patched if tag == "torch_ln" else orig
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
    F.layer_norm = orig
    row["max_abs_diff"] = max(((outs["torch_ln"][k] - v).abs().max().item() for k, v in outs["before"].items()
                               if v.numel()), default=0.0)
    row["before_vs_before2"] = max(((outs["before2"][k] - v).abs().max().item() for k, v in outs["before"].items()
                                    if v.numel()), default=0.0)
    print(json.dumps(row), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps({**row, "command": f"bash results/kgap_trt/ocr_v5rec/env.sh lnf results/kgap_trt/torch_ln/family_probe.py {out} {spec}"}) + "\n")
    del m, outs
    torch.cuda.empty_cache()
