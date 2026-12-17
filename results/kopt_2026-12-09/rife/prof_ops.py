"""Where Grounding DINO's generic elementwise (copy) kernels come from: CUDA time per (aten op, input shapes, stack).

python prof_copies.py REF H W MODE
"""
import sys

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

ref, h, w, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.manual_seed(0)
m = fastforks.load(ref, mode=mode, device="cuda", cuda_graphs=False)
args, kw = bench_inputs(m, BenchSize(h, w, 8))
for _ in range(5):
    m(*args, **kw)
torch.cuda.synchronize()
acts = [torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]
with torch.profiler.profile(activities=acts, record_shapes=True, with_stack=True) as p:
    m(*args, **kw)
    torch.cuda.synchronize()
rows = []
for e in p.key_averages(group_by_input_shape=True, group_by_stack_n=6):
    if e.key in ("aten::copy_", "aten::clone", "aten::contiguous", "aten::reshape", "aten::to", "aten::_to_copy",
                 "aten::cat", "aten::add", "aten::mul", "aten::masked_fill", "aten::where", "aten::sub", "aten::div", "aten::grid_sampler_2d", "aten::upsample_bilinear2d", "aten::addcdiv", "aten::lerp", "aten::fill_", "aten::index", "aten::add_", "aten::_to_copy"):
        t = getattr(e, "device_time_total", 0) or getattr(e, "cuda_time_total", 0)
        if t > 20:
            rows.append((t / 1e3, e.count, e.key, str(e.input_shapes)[:110], " | ".join(s.split("/")[-1] for s in e.stack[:6])))
rows.sort(reverse=True)
tot = sum(r[0] for r in rows)
print(f"== {ref} {mode} {h}x{w}: listed ops {tot:.3f} ms")
for r in rows[:45]:
    print(f"{r[0]:7.3f} ms {r[1]:4d}x {r[2]:16s} {r[3]}\n      {r[4][:300]}")
