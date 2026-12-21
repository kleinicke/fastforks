"""Old (per-model regress.py, HEAD) vs shared stereo/_regress.py on the same inputs: max |diff| per variant."""
import importlib.util, sys
import torch
from fastforks.stereo._regress import upsample_softmax_regress as new

def old(path):
    spec = importlib.util.spec_from_file_location("old_" + path.split("/")[-2], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.upsample_softmax_regress

B = sys.argv[1] + "/src/fastforks/stereo/models/"
g, p, c = old(B + "gwcnet/regress.py"), old(B + "psmnet/regress.py"), old(B + "cas_gwcnet/regress.py")
rng = torch.Generator(device="cuda").manual_seed(0)
for dt in (torch.float16, torch.float32):
    cost = torch.randn(1, 1, 48, 136, 240, device="cuda", generator=rng).to(dt) * 4
    for fused in (False, True):
        a, b = g(cost, 192, 544, 960, fused=fused), new(cost, 192, 544, 960, fused=fused)
        print("gwcnet", dt, fused, (a - b).abs().max().item())
        a, b = p(cost, 192, 544, 960, fused=fused), new(cost, 192, 544, 960, rows=128, fused=fused)
        print("psmnet", dt, fused, (a - b).abs().max().item())
        u = torch.linspace(0, 190, 192, device="cuda").view(1, 192, 1, 1)
        a, b = c(cost, u, 544, 960, fused=fused), new(cost, u, 544, 960, fused=fused)
        print("cas uniform", dt, fused, (a - b).abs().max().item(), "rel", ((a - b).abs().max() / a.abs().max()).item())
        v = (u + torch.rand(1, 1, 544, 960, device="cuda", generator=rng)).contiguous()
        a, b = c(cost, v, 544, 960, fused=fused), new(cost, v, 544, 960, fused=fused)
        print("cas per-pixel", dt, fused, (a - b).abs().max().item())
# tail time / peak, uniform hypotheses: old sum vs new GEMV (portable)
cost = torch.randn(1, 1, 48, 136, 240, device="cuda", generator=rng).half() * 4
u = torch.linspace(0, 190, 192, device="cuda").view(1, 192, 1, 1)
for name, f in (("old sum", lambda: c(cost, u, 544, 960)), ("new gemv", lambda: new(cost, u, 544, 960))):
    for _ in range(3): f()
    torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(10):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); f(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    print(name, "median ms", sorted(ts)[5], "peak extra MiB", (torch.cuda.max_memory_allocated() - base) / 2**20)
