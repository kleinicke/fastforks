"""Where retinaface-mobilenet0.25 host time goes at 1080p: CPU self time by op (torch.profiler, 10 calls)."""
import time, warnings
import torch, fastforks
from torch.profiler import ProfilerActivity, profile
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
m = fastforks.load("retinaface-mobilenet0.25", mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
print(type(m), [a for a in vars(m)][:20])
with torch.inference_mode():
    for _ in range(10): m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=False) as p:
        for _ in range(10): m(*args, **kw)
        torch.cuda.synchronize()
print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=35, max_name_column_width=70))
with torch.inference_mode():
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(30): m(*args, **kw)
    torch.cuda.synchronize(); print("wall ms", (time.perf_counter() - t) / 30 * 1e3)
