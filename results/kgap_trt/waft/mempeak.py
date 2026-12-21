"""Peak memory (over resident, MiB) inside each top-level child module of a kernels call, graphs off.
usage: mempeak.py REF H W"""
import sys
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
net = m._runner.net
resident = torch.cuda.memory_allocated()
peaks = {}


def pre(name):
    def f(mod, a):
        torch.cuda.synchronize()
        e = peaks.setdefault(name, [0, 0])
        e[0] = max(e[0], (torch.cuda.memory_allocated() - resident) / 2**20)
        torch.cuda.reset_peak_memory_stats()
    return f


def post(name):
    def f(mod, a, out):
        torch.cuda.synchronize()
        peaks[name][1] = max(peaks[name][1], (torch.cuda.max_memory_allocated() - resident) / 2**20)
    return f


for name, c in net.named_children():
    c.register_forward_pre_hook(pre(name))
    c.register_forward_hook(post(name))
with torch.inference_mode():
    if hasattr(m._runner, "_graphs"):
        m._runner._graphs.enabled = False
    m(*args, **kw)
    torch.cuda.synchronize()
    peaks.clear()
    torch.cuda.reset_peak_memory_stats()
    m(*args, **kw)
    print(f"call peak {(torch.cuda.max_memory_allocated() - resident) / 2**20:.1f}")
for k, (a, p) in peaks.items():
    print(f"{k:20s} entry {a:8.1f} peak {p:8.1f}")
