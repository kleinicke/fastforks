"""Kernels call time with Linux graph admission forced on vs default (eager), same input: owner-decision data.
usage: graphon.py REF H W"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core import linux_graph_defaults
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
orig = linux_graph_defaults.allows


def bench(tag):
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
    pk = torch.cuda.max_memory_allocated() / 2**20
    pr = torch.cuda.max_memory_reserved() / 2**20
    print(f"{ref} {h}x{w} {tag}: {statistics.median(rounds):.2f} ms peak alloc {pk:.1f} reserved {pr:.1f} MiB")


bench("default(eager on linux)")
out0 = m(*args, **kw)
linux_graph_defaults.allows = lambda *a, **k: True
bench("graphs forced on")
out1 = m(*args, **kw)
a = out0 if isinstance(out0, torch.Tensor) else next(v for v in (vars(out0).values() if not isinstance(out0, dict) else out0.values()) if isinstance(v, torch.Tensor))
b = out1 if isinstance(out1, torch.Tensor) else next(v for v in (vars(out1).values() if not isinstance(out1, dict) else out1.values()) if isinstance(v, torch.Tensor))
print("max abs diff", (a.float() - b.float()).abs().max().item())
