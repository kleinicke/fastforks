"""CUDA kernel profile of the portable nlf-l network (fp16, 5 crops). usage: profile_kernels.py DTYPE"""
import sys, torch
import fastforks.pose as task
import fastforks.pose.models.nlf.model as M
dt = sys.argv[1]
m = task.load("nlf-l", dtype=dt)
run = next(v for v in vars(m).values() if isinstance(v, M.Portable))
x = torch.rand(5, 3, 384, 384, device="cuda", dtype=run.ctx.torch_dtype).contiguous(memory_format=run.layout)
with torch.inference_mode():
    for _ in range(3): run._decoded(x)
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(3): run._decoded(x)
        torch.cuda.synchronize()
tot = sum(e.device_time_total for e in p.key_averages()) / 3
print("total cuda ms/call", tot / 1e3)
rows = sorted(p.key_averages(), key=lambda e: -e.device_time_total)[:14]
for e in rows:
    print(f"{e.device_time_total/3/1e3:8.2f} ms {e.count//3:5d}x  {e.key[:110]}")
