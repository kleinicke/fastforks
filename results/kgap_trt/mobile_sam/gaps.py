"""GPU idle gaps of one kernels call (after warm-ups) and the python/torch ops running then. usage: gaps.py REF H W [MIN_US]"""
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
mn = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
ev = p.events()
gpu = sorted((e.time_range.start, e.time_range.end, e.name) for e in ev if e.device_type == torch.autograd.DeviceType.CUDA)
cpu = [e for e in ev if e.device_type == torch.autograd.DeviceType.CPU]
t0 = min(e.time_range.start for e in cpu)
t1 = max(max(e.time_range.end for e in cpu), gpu[-1][1])
busy = 0.0
end = gpu[0][0]
gaps = [(gpu[0][0] - t0, t0, gpu[0][0])]
for s, e, _ in gpu:
    if s > end:
        gaps.append((s - end, end, s))
    busy += max(0.0, e - max(s, end))
    end = max(end, e)
gaps.append((t1 - end, end, t1))
print(f"{ref} {h}x{w}: wall {(t1 - t0) / 1e3:.2f} ms, gpu busy {busy / 1e3:.2f} ms, {len(gpu)} gpu events")
for g, a, b in sorted(gaps, reverse=True)[:25]:
    if g < mn:
        break
    ops = [e for e in cpu if e.time_range.start < b and e.time_range.end > a and (e.time_range.end - e.time_range.start) > 0.5 * g]
    ops.sort(key=lambda e: e.time_range.end - e.time_range.start)
    names = []
    for e in ops[:4]:
        st = [s for s in (e.stack or []) if "/fastforks/" in s][:1]
        names.append(f"{e.name[:50]}{' @' + st[0].split('/fastforks/')[-1][:70] if st else ''}")
    print(f"{g:8.1f} us at +{(a - t0) / 1e3:6.2f} ms: {' | '.join(names)}")
