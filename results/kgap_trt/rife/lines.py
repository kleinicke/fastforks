"""GPU time per fastforks source line (eager call, graphs off; cuda events around top-level torch calls).
usage: lines.py REF H W [TOPN]"""
import sys
import traceback
import warnings
from collections import defaultdict

import torch
from torch.overrides import TorchFunctionMode

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
r = m._runner
if getattr(r, "graphs", None) is not None:
    r.graphs = None
rec = []


class Mode(TorchFunctionMode):
    depth = 0

    def __torch_function__(self, func, types, a=(), k=None):
        k = k or {}
        if Mode.depth:
            return func(*a, **k)
        fr = [f for f in traceback.extract_stack()[:-1] if "/src/fastforks/" in f.filename and "_core/" not in f.filename]
        site = " < ".join(f"{f.filename.split('/src/fastforks/')[-1].split('/')[-1]}:{f.lineno}" for f in fr[-2:][::-1])
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        Mode.depth += 1
        e0.record()
        try:
            return func(*a, **k)
        finally:
            e1.record()
            Mode.depth -= 1
            rec.append((f"{getattr(func, '__name__', str(func))} @ {site}", e0, e1))


with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    for _ in range(3):
        rec.clear()
        with Mode():
            m(*args, **kw)
        torch.cuda.synchronize()
agg = defaultdict(lambda: [0.0, 0])
for name, e0, e1 in rec:
    a = agg[name]
    a[0] += e0.elapsed_time(e1)
    a[1] += 1
print(f"{ref} {h}x{w} total {sum(v[0] for v in agg.values()):.2f} ms (events, includes gaps)")
for n, (t, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[: int(sys.argv[4]) if len(sys.argv) > 4 else 40]:
    print(f"{t:7.3f} {c:3d}x {n}")
