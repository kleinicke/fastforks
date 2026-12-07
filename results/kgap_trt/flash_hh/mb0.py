"""flash64_r*_hh census + microbench: the attention shapes of REFS (one call each, kernels mode, bench input), then
us per launch (median of 7 x 10) and TFLOP/s (4 B H N^2 64) of flash64 hh vs torch SDPA (flash backend).
usage: mb0.py REF:H:W ..."""
import statistics
import sys
import warnings
from collections import Counter

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import fastbb

warnings.filterwarnings("ignore")
dev = torch.device("cuda")
shapes = Counter()
_run = fastbb.Flash64._run


def rec(variant, q, k, v, scale):
    shapes[(variant, *q.shape, q.stride(1))] += 1
    return _run(variant, q, k, v, scale)


fastbb.Flash64._run = staticmethod(rec)
for spec in sys.argv[1:]:
    ref, h, w = spec.split(":")
    shapes.clear()
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(int(h), int(w)))
    with torch.inference_mode():
        m(*args, **kw)
    torch.cuda.synchronize()
    print(f"## {ref} {h}x{w}: {dict(shapes)}", flush=True)
    del m
    torch.cuda.empty_cache()
fastbb.Flash64._run = staticmethod(_run)


def t_us(fn, n=10, rounds=7):
    for _ in range(3):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    r = []
    for _ in range(rounds):
        s.record()
        for _ in range(n):
            fn()
        e.record()
        e.synchronize()
        r.append(s.elapsed_time(e) * 1000 / n)
    return statistics.median(r)


for b, n, hh in [(1, 8160, 6), (1, 32640, 6), (1, 4096, 12), (2, 2738, 16), (1, 16384, 8)]:
    q, k, v = (torch.randn(b, n, hh, 64, device=dev, dtype=torch.float16) for _ in range(3))
    fl = 4 * b * hh * n * n * 64
    a = t_us(lambda: _run("hh", q, k, v, 0.125))
    c = t_us(lambda: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)))
    print(f"B{b} N{n} H{hh}: hh {a:.1f} us {fl / a / 1e6:.1f} TF/s | sdpa {c:.1f} us {fl / c / 1e6:.1f} TF/s", flush=True)
