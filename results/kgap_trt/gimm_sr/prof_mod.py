"""gimm-vfi kernels at 1080p: CUDA time per sub-module (record_function ranges from forward hooks) and per aten op
+ input shape. usage: prof_mod.py REF [H W]"""
import sys, time, warnings
import torch, fastforks
from torch.profiler import ProfilerActivity, profile, record_function
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref = sys.argv[1]
h, w = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1080, 1920)
m = fastforks.load(ref, mode="kernels", device="cuda")
net = m.runner.net if hasattr(m, "runner") else m._runner.net
ranges = {}
for name, mod in net.named_modules():
    if name and name.count(".") <= 1:
        def pre(mod, a, name=name):
            r = record_function("M:" + name); r.__enter__(); ranges.setdefault(id(mod), []).append(r)
        def post(mod, a, o):
            ranges[id(mod)].pop().__exit__(None, None, None)
        mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)
args, kw = bench_inputs(m, BenchSize(h, w, 1))
with torch.inference_mode():
    for _ in range(3): m(*args, **kw)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(5): m(*args, **kw)
    torch.cuda.synchronize()
    print(f"### {ref} {h}x{w} wall {(time.perf_counter() - t) / 5 * 1e3:.1f} ms")
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True) as p:
        for _ in range(2): m(*args, **kw)
        torch.cuda.synchronize()
ka = p.key_averages()
print("-- modules (CUDA ms/call incl. children)")
for e in sorted((e for e in ka if e.key.startswith("M:")), key=lambda e: -e.device_time_total):
    print(f"  {e.device_time_total / 2e3:8.2f} {e.count // 2:4d}x {e.key}")
print("-- aten ops by shape (self CUDA ms/call)")
for e in sorted(p.key_averages(group_by_input_shape=True), key=lambda e: -e.self_device_time_total)[:40]:
    if e.key.startswith("M:"): continue
    print(f"  {e.self_device_time_total / 2e3:8.2f} {e.count // 2:4d}x {e.key[:40]} {str(e.input_shapes)[:150]}")
