"""VDA-s video 88x480x640: time split (encoder / head / write) and the top CUDA kernels, kernels vs portable."""
import sys, time, torch
from fastforks import depth
mode = sys.argv[1]
torch.manual_seed(0)
m = depth.load("video-depth-anything-s", mode=mode, device="cuda")
x = torch.rand(88, 3, 480, 640, device="cuda")
r = m.runner if hasattr(m, "runner") else m._runner
acc = {"enc": 0.0, "head": 0.0, "write": 0.0}
def wrap(name, key):
    f = getattr(r, name)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); o = f(*a, **k); torch.cuda.synchronize(); acc[key] += time.perf_counter() - t; return o
    setattr(r, name, g)
for _ in range(2): m.video(x)
torch.cuda.synchronize(); t = time.perf_counter(); m.video(x); torch.cuda.synchronize(); print(mode, "total ms", round((time.perf_counter() - t) * 1e3, 1))
wrap("_encode_frames", "enc"); wrap("_window", "head"); wrap("_write_window", "write")
m.video(x)
print(mode, {k: round(v * 1e3, 1) for k, v in acc.items()})
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    m.video(x); torch.cuda.synchronize()
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=90))
