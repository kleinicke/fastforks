"""Microbench: LoFTR coarse_matches (dual-softmax over the [L, S] float32 similarity) on the model's own coarse features
of the bench input. v0 = the kernels runner's `_coarse_matches`; v1 = the similarity as a float16 GEMM with float32
accumulate and output (the features are float16, so the products are exact) and the 1 / (C temperature) scaling as
its alpha (no division pass). Times in ms (median of 7 x 5 calls); matches compared with v0.
usage: mb_coarse.py REF H W [prof]"""
import sys
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import dual_softmax

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, _ = bench_inputs(m, BenchSize(h, w))
net = m._runner.net
lo = net.loftr
with torch.inference_mode():
    (g0, _), (g1, _) = net.prepare(args[0]), net.prepare(args[1])
    c0, c1, _, _ = lo.features(g0, g1)
    hw0, hw1 = tuple(c0.shape[-2:]), tuple(c1.shape[-2:])
    f0, f1 = lo.coarse(c0, c1)
print("features", f0.shape, f0.dtype, flush=True)


def v1(feat0, feat1, hw0, hw1):
    c = feat0.shape[-1]
    logits = torch.mm(feat0[0], feat1[0].mT, out_dtype=torch.float32)
    logits = torch.addmm(logits, feat0[0], feat1[0].mT, torch.float32, beta=0, alpha=1 / (c * lo.temperature))
    p = dual_softmax.normalize_(logits)
    scores, cols = p.max(1)
    keep = (scores > lo.thr) & (scores == p.amax(0)[cols])
    if lo.border_rm:
        keep &= lo._inside(hw0, p.device) & lo._inside(hw1, p.device)[cols]
    rows = torch.where(keep)[0]
    return rows, cols[rows], scores[rows]


def v1b(feat0, feat1, hw0, hw1):
    c = feat0.shape[-1]
    logits = torch.mm(feat0[0], feat1[0].mT, out_dtype=torch.float32).mul_(1 / (c * lo.temperature))
    p = dual_softmax.normalize_(logits)
    scores, cols = p.max(1)
    keep = (scores > lo.thr) & (scores == p.amax(0)[cols])
    if lo.border_rm:
        keep &= lo._inside(hw0, p.device) & lo._inside(hw1, p.device)[cols]
    rows = torch.where(keep)[0]
    return rows, cols[rows], scores[rows]


def t(fn, k=5, r=7):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(r):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(k):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / k)
    return sorted(ts)[r // 2]


with torch.inference_mode():
    r0 = lo.coarse_matches(f0, f1, hw0, hw1)
    print(f"v0: {t(lambda: lo.coarse_matches(f0, f1, hw0, hw1)):.3f} ms  matches {r0[0].numel()}", flush=True)
    for name, fn in (("v1_addmm_alpha", v1), ("v1b_mm_mul", v1b)):
        try:
            r = fn(f0, f1, hw0, hw1)
        except Exception as e:  # noqa: BLE001
            print(name, "failed", repr(e)[:200], flush=True)
            continue
        same = r[0].numel() == r0[0].numel() and bool((r[0] == r0[0]).all()) and bool((r[1] == r0[1]).all())
        common = len(set(zip(r[0].tolist(), r[1].tolist(), strict=True)) & set(zip(r0[0].tolist(), r0[1].tolist(), strict=True)))
        print(f"{name}: {t(lambda fn=fn: fn(f0, f1, hw0, hw1)):.3f} ms  matches {r[0].numel()} identical {same} "
              f"common {common}  score max diff {(r[2][:0].sum() if not same else (r[2] - r0[2]).abs().max()).item():.3e}",
              flush=True)
    if "prof" in sys.argv:
        from collections import defaultdict

        from torch.profiler import ProfilerActivity, profile
        for name, fn in (("v0", lo.coarse_matches), ("v1b", v1b)):
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                fn(f0, f1, hw0, hw1)
                torch.cuda.synchronize()
            agg = defaultdict(lambda: [0.0, 0])
            for ev in p.events():
                if ev.device_type.name == "CUDA":
                    agg[ev.name][0] += ev.device_time / 1000
                    agg[ev.name][1] += 1
            print(f"--- {name} total {sum(v[0] for v in agg.values()):.3f} ms")
            for k, (tt, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:10]:
                print(f"{tt:8.3f} {c:3d}x {k[:110]}")
