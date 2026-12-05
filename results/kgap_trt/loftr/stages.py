"""Per-stage GPU time of one LoFTR call (CUDA events around each LoFTR method; median of 9 calls after 3 warm-ups) and
the match count. usage: stages.py REF MODE H W"""
import statistics
import sys
import warnings
from collections import defaultdict

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, mode, h, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
m = fastforks.load(ref, mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
net = m._runner.net.loftr
times: dict[str, list] = defaultdict(list)
cur: dict[str, list] = defaultdict(list)


def wrap(obj, name, label):
    f = getattr(obj, name)

    def g(*a, **k):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        r = f(*a, **k)
        e.record()
        cur[label].append((s, e))
        return r
    setattr(obj, name, g)


_cm = net.coarse_matches


def _count(*a, **k):
    r = _cm(*a, **k)
    net._nm = int(r[0].shape[0])
    return r


net.coarse_matches = _count
for name in ("features", "coarse", "coarse_matches", "fine"):
    wrap(net, name, name)
wrap(net.fine_preprocess, "forward", "fine_preprocess")
wrap(net.loftr_fine, "forward", "loftr_fine")
nm = 0
with torch.inference_mode():
    for it in range(12):
        cur.clear()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = m(*args, **kw)
        e.record()
        torch.cuda.synchronize()
        if it >= 3:
            times["total"].append(s.elapsed_time(e))
            for k, v in cur.items():
                times[k].append(sum(a.elapsed_time(b) for a, b in v))
        nm = net._nm
print(f"{ref} {mode} {h}x{w}: matches {nm}")
for k, v in times.items():
    print(f"  {k:16s} {statistics.median(v):8.3f} ms")
