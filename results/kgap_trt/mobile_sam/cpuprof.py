"""Host time of kernels calls (graphs on): wall per call, sync-free host time per call, cProfile top functions.
usage: cpuprof.py REF H W [N]"""
import cProfile
import pstats
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        m(*args, **kw)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t) / n * 1e3
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(n):
        m(*args, **kw)
    torch.cuda.synchronize()
    pr.disable()
print(f"{ref} {h}x{w}: wall {wall:.2f} ms per call")
st = pstats.Stats(pr)
st.sort_stats("cumulative").print_stats(45)
