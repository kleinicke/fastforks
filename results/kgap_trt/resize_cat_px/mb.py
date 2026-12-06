"""resize_cat_px vs resize_cat: the call shapes of u2net / u2netp / isnet (kernels mode, bench input H x W) recorded
from one call each, then bit-equality and GPU time per shape (CUDA-graph replays of 20 calls, median of 7, us) and a
random-shape bit-equality sweep (mb3.log: with a
since-dropped x2 column, two pixels per thread). usage: mb.py H W"""
import collections
import sys
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import resize_cat as rc
from fastforks.kernels import resize_cat_px as px
from fastforks.matting import _decoder

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
dev = torch.device("cuda")
calls = collections.Counter()


def rec(x, skip):
    calls[(tuple(x.shape), tuple(skip.shape))] += 1
    return rc.resize_cat(x, skip)


_decoder.resize_cat = rec


def gpu_us(fn, n=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(n):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(7):
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / n)
    return sorted(ts)[3]


def pair(xs, ss):
    x = torch.randn(xs, device=dev).half().contiguous(memory_format=torch.channels_last)
    s = torch.randn(ss, device=dev).half().contiguous(memory_format=torch.channels_last)
    return x, s


print(torch.cuda.get_device_name(), flush=True)
with torch.inference_mode():
    for ref in ("u2net", "u2netp", "isnet-general-use"):
        calls.clear()
        m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(h, w, 8))
        m(*args, **kw)
        torch.cuda.synchronize()
        del m
        tot1 = tot2 = 0.0
        print(f"== {ref} {h}x{w}: {sum(calls.values())} calls", flush=True)
        for (xs, ss), cnt in sorted(calls.items(), key=lambda kv: -kv[0][1][2] * kv[0][1][3]):
            x, s = pair(xs, ss)
            same = torch.equal(rc.resize_cat(x, s), px.resize_cat(x, s))
            t1 = gpu_us(lambda x=x, s=s: rc.resize_cat(x, s))
            t2 = gpu_us(lambda x=x, s=s: px.resize_cat(x, s))
            tot1 += cnt * t1
            tot2 += cnt * t2
            print(f"{xs} + {ss} x{cnt}: {t1:.1f} -> {t2:.1f} us {'bit-equal' if same else 'DIFFER'}", flush=True)
        print(f"total {ref}: {tot1:.1f} -> {tot2:.1f} us", flush=True)
        torch.cuda.empty_cache()
    g = torch.Generator().manual_seed(0)
    bad = 0
    for _ in range(300):
        n, c, k = (int(v) for v in (torch.randint(1, 3, (1,), generator=g), 8 * torch.randint(1, 65, (1,), generator=g),
                                    8 * torch.randint(1, 65, (1,), generator=g)))
        ih, iw, oh, ow = (int(v) for v in torch.randint(1, 200, (4,), generator=g))
        x, s = pair((n, c, ih, iw), (n, k, oh, ow))
        x = x * 100
        ref = rc.resize_cat(x, s)
        bad += not torch.equal(ref, px.resize_cat(x, s))
    print(f"random sweep: {bad} of 300 differ", flush=True)
