"""Kernels-mode profile of one ref (shipped state): graph-replay GPU kernels by name, then an eager pass attributing
aten add / copy / cudnn convs (with NCHW<->NHWC transforms) to their Python source line. usage: prof.py REF H W"""
import sys, time, warnings
import torch, fastforks
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
with torch.inference_mode():
    for _ in range(10): m(*args, **kw)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(20): m(*args, **kw)
    torch.cuda.synchronize(); wall = (time.perf_counter() - t) / 20 * 1e3
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(3): m(*args, **kw)
        torch.cuda.synchronize()
evs = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
agg = {}
for e in evs:
    k = e.name[:110]; a = agg.setdefault(k, [0.0, 0]); a[0] += e.device_time / 3; a[1] += 1
tot = sum(a[0] for a in agg.values()) / 1e3
print(f"### {ref} {h}x{w} wall {wall:.3f} ms, kernel sum {tot:.3f} ms, {sum(a[1] for a in agg.values())//3} kernels/call")
for k, (us, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:40]:
    print(f"{us/1e3:7.3f} {n//3:4d}x {k}")
r = m._runner
if hasattr(r, "release_graphs"): r.release_graphs()
import fastforks._core.linux_graph_defaults as lgd
with torch.inference_mode():
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], with_stack=True) as p:
        m(*args, **kw); torch.cuda.synchronize()
print(f"### {ref} eager aten ops by source line (self GPU ms; graphs may be on, then empty)")
rows = [e for e in p.key_averages(group_by_stack_n=4) if e.key.startswith("aten::") and e.self_device_time_total > 20]
for e in sorted(rows, key=lambda e: -e.self_device_time_total)[:45]:
    st = " <- ".join(s for s in e.stack if "fastforks" in s or "inspyre" in s)[:300]
    print(f"{e.self_device_time_total/1e3:7.3f} {e.count:4d}x {e.key:26s} {st}")
