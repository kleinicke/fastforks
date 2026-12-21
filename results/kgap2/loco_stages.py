"""Per-stage synchronised GPU time of one LocoTrack kernels call (bench input), plus the kernel profile per stage.

python results/kgap2/loco_stages.py REF HxW MODE
"""

from __future__ import annotations

import collections
import statistics
import sys
import time

import torch

from fastforks import tracking
from fastforks._core.bench import BenchSize, bench_inputs

ref, size, mode = sys.argv[1], sys.argv[2], sys.argv[3]
h, w = (int(v) for v in size.split("x"))
m = tracking.load(ref, mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 8))
runner = m._runner if hasattr(m, "_runner") else None
net = None
for obj in (m, runner):
    if obj is not None and hasattr(obj, "net"):
        net = obj.net
if net is None:
    for name in dir(m):
        v = getattr(m, name, None)
        if hasattr(v, "net"):
            net = v.net
            break
times: dict[str, list[float]] = collections.defaultdict(list)


def wrap(obj, attr, label):
    f = getattr(obj, attr)

    def g(*a, **k):
        with torch.profiler.record_function("ST_" + label):
            return f(*a, **k)

    setattr(obj, attr, g)


wrap(net, "frame_features", "frame_features")
wrap(net, "features", "features")
wrap(net, "initial", "initial")
wrap(net, "refine", "refine")
for i, c in enumerate(net.cmdtop):
    wrap(c, "forward", f"cmdtop{i}")
wrap(net.torch_pips_mixer, "forward", "mixer")


def call():
    with torch.inference_mode():
        m(*args, **kw)


for _ in range(3):
    call()
torch.cuda.synchronize()
tot = []
for _ in range(5):
    t = time.perf_counter()
    call()
    torch.cuda.synchronize()
    tot.append((time.perf_counter() - t) * 1e3)
print(f"{ref} {size} {mode}: wall {statistics.median(tot):.2f} ms")
N = 3
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]
) as prof:
    for _ in range(N):
        call()
    torch.cuda.synchronize()
ann, kern = [], []
for e in prof.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        (ann if e.name.startswith("ST_") else kern).append(e)
order = [
    "ST_mixer",
    "ST_cmdtop0",
    "ST_cmdtop1",
    "ST_cmdtop2",
    "ST_initial",
    "ST_features",
    "ST_frame_features",
    "ST_refine",
]
ann.sort(key=lambda e: order.index(e.name) if e.name in order else 99)
per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
for k in kern:
    s0 = k.time_range.start
    lab = "other"
    for a in ann:
        if a.time_range.start <= s0 <= a.time_range.end:
            lab = a.name
            break
    r = per[lab][k.name[:90]]
    r[0] += 1
    r[1] += k.device_time / 1e3
for lab, ks in sorted(per.items(), key=lambda kv: -sum(v[1] for v in kv[1].values())):
    print(f"{lab}: {sum(v[1] for v in ks.values()) / N:.2f} ms, {sum(v[0] for v in ks.values()) / N:.0f} kernels")
    for name, (c, t) in sorted(ks.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"    {t / N:7.3f} x{c / N:5.1f} {name}")
