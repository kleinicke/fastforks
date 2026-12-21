"""sr_conv `_tile` rules A/B in one process, interleaved rounds: current rule vs cfg 4 for 32 < k <= 64 (`k48_64`) vs
cfg 4 for k <= 64 (`k64`). bench_inputs at H x W, 4 warm-ups per rule, median of 3 rounds x median of 5 (wall, synced).
usage: rules.py REF H W"""
import json
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import sr_conv

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cur = sr_conv._tile
RULES = {
    "current": cur,
    "k48_64": lambda k, p: 4 if 32 < k <= 64 else cur(k, p),
    "k64": lambda k, p: 4 if k <= 64 else cur(k, p),
}
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kwargs = bench_inputs(m, BenchSize(h, w))
outs, times = {}, {r: [] for r in RULES}
with torch.inference_mode():
    for name, rule in RULES.items():
        sr_conv._tile = rule
        for _ in range(4):
            res = m(*args, **kwargs)
        torch.cuda.synchronize()
        outs[name] = res
    for _ in range(3):
        for name, rule in RULES.items():
            sr_conv._tile = rule
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                m(*args, **kwargs)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            times[name].append(statistics.median(ts))


def first_tensor(r):
    for v in vars(r).values() if hasattr(r, "__dict__") else r.__dataclass_fields__:
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            return v
    return None


base = first_tensor(outs["current"])
row = {"ref": ref, "input": f"{h}x{w}"}
for name in RULES:
    row[name] = round(statistics.median(times[name]) * 1e3, 3)
    o = first_tensor(outs[name])
    row[f"{name}_maxdiff"] = None if base is None else float((o.float() - base.float()).abs().max())
print(json.dumps(row))
