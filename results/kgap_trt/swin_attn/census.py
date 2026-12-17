"""Swin v1 window-attention census: every `swin_v1.fast._attention` call of one kernels-mode call per REF (bench
input), grouped by (q shape [B, nW, nH, N, Dh], q strides, shifted), with the summed call time (events + sync per call,
so it includes the bias + mask add) and the GFLOP of the two products.
usage: census.py REF:H:W ..."""
import sys
import warnings
from collections import defaultdict

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
import fastforks.shared.swin_v1.fast  # noqa: F401

fast = sys.modules["fastforks.shared.swin_v1.fast"]

warnings.filterwarnings("ignore")
rows = defaultdict(lambda: [0, 0.0])
_att = fast._attention


def rec(q, k, v, bias, mask):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    o = _att(q, k, v, bias, mask)
    e.record()
    e.synchronize()
    key = (tuple(q.shape), tuple(q.stride()), mask is not None)
    rows[key][0] += 1
    rows[key][1] += s.elapsed_time(e)
    return o


fast._attention = rec
for spec in sys.argv[1:]:
    ref, h, w = spec.split(":")
    rows.clear()
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(int(h), int(w)))
    with torch.inference_mode():
        m(*args, **kw)  # first call (graph capture may follow)
        rows.clear()
        m(*args, **kw)
    torch.cuda.synchronize()
    tot = sum(r[1] for r in rows.values())
    print(f"## {ref} {h}x{w}: {sum(r[0] for r in rows.values())} calls, {tot:.2f} ms (synced)", flush=True)
    for (shape, stride, shifted), (n, ms) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
        b, nw, nh, nn, d = shape
        gf = 4 * b * nw * nh * nn * nn * d / 1e9
        print(f"  {shape} stride={stride} shifted={shifted}: {n}x {ms:.2f} ms, {gf:.2f} GFLOP per call", flush=True)
    del m
    torch.cuda.empty_cache()
