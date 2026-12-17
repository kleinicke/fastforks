import sys, time, torch
import fastforks.pose as task
import fastforks.pose.models.nlf.model as M
dt = sys.argv[1]
m = task.load("nlf-l", dtype=dt)
run = next(v for v in vars(m).values() if isinstance(v, M.Portable))
x = torch.rand(5, 3, 384, 384, device="cuda", dtype=run.ctx.torch_dtype)
def t(f, k=9):
    for _ in range(4): f()
    torch.cuda.synchronize(); xs=[]
    for _ in range(k):
        a=time.perf_counter(); f(); torch.cuda.synchronize(); xs.append((time.perf_counter()-a)*1e3)
    return sorted(xs)[k//2]
with torch.inference_mode():
    ref = run._decoded(x); print("nchw", t(lambda: run._decoded(x)))
    run.net.to(memory_format=torch.channels_last)
    xc = x.contiguous(memory_format=torch.channels_last)
    got = run._decoded(xc); print("cl", t(lambda: run._decoded(xc)), "maxdiff", (got-ref).abs().max().item())
