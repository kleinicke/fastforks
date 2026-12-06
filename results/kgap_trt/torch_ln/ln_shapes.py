"""The fp16 last-dim `F.layer_norm` calls of one kernels-mode call (bench input) by shape, and per shape the GPU time of
PyTorch's kernel, `torch_ln` and a copy (CUDA graph of 20 calls, median of 3), weighted by the call count.
usage: ln_shapes.py REF:HxW [REF:HxW ...]"""
import collections
import statistics
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import torch_ln

warnings.filterwarnings("ignore")
orig = F.layer_norm
seen = collections.Counter()


def spy(x, shape, weight=None, bias=None, eps=1e-5):
    if len(shape) == 1 and x.ndim and shape[0] == x.shape[-1]:
        seen[(x.numel() // x.shape[-1], x.shape[-1], str(x.dtype)[6:], torch_ln.supported(x, weight, bias))] += 1
    return orig(x, shape, weight, bias, eps)


def tg(fn, reps=20):
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    meds = []
    for _ in range(3):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        graph.replay()
        s.record()
        for _ in range(5):
            graph.replay()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / 5 / reps * 1e3)
    return statistics.median(meds)


for spec in sys.argv[1:]:
    ref, size = spec.split(":")
    h, w = (int(v) for v in size.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w, 8))
    seen.clear()
    F.layer_norm = spy
    with torch.inference_mode():
        m(*args, **kw)
    F.layer_norm = orig
    del m
    torch.cuda.empty_cache()
    tot = collections.Counter()
    print(f"== {ref} {size}")
    for (rows, c, dt, ok), n in sorted(seen.items(), key=lambda kv: -kv[0][0] * kv[0][1] * kv[1]):
        if dt != "float16" or not ok:
            print(f"  {rows}x{c} {dt} supported={ok} x{n}")
            continue
        x = (torch.randn(rows, c, device="cuda") * 3).half()
        wt, b = torch.randn(c, device="cuda").half(), torch.randn(c, device="cuda").half()
        o = torch.empty_like(x)
        us = {"torch": tg(lambda: F.layer_norm(x, (c,), wt, b, 1e-6)), "torch_ln": tg(lambda: torch_ln.layer_norm(x, wt, b, 1e-6)),
              "copy": tg(lambda: o.copy_(x))}
        for k, v in us.items():
            tot[k] += v * n
        print(f"  {rows}x{c} x{n}: " + " | ".join(f"{k} {v:.1f} us" for k, v in us.items()), flush=True)
        del x, o
    print(f"  total per call: " + " | ".join(f"{k} {v / 1e3:.2f} ms" for k, v in tot.items()), flush=True)
