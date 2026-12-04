"""Kernels-mode profile per aten op and input shape (self CUDA time), plus the kernel names under the top ops.

usage: prof4.py REF[:HxW] ...
"""
import sys, gc, warnings
import torch, fastforks, fastforks._core.errors
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")

for spec in sys.argv[1:]:
    ref, _, size = spec.partition(":")
    h, w = (int(v) for v in (size or "994x1482").split("x"))
    try:
        m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
    except fastforks._core.errors.UnknownOptionError:
        m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w, 1))
    with torch.inference_mode():
        for _ in range(3): m(*args, **kw)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True) as p:
            m(*args, **kw); torch.cuda.synchronize()
    print(f"### {ref} {h}x{w}")
    print(p.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=45, max_name_column_width=60, max_shapes_column_width=110))
    del m; gc.collect(); torch.cuda.empty_cache()
