"""Marigold V2 518x770: peak allocated per stage (VAE encode, DiT, VAE decode) for portable vs kernels."""
import sys, torch
from fastforks import depth
from fastforks.depth._api import bench_inputs
from fastforks._core.bench import BenchSize
mode = sys.argv[1]
m = depth.load("marigold-v2-depth", mode=mode, device="cuda")
a, k = bench_inputs(m, BenchSize(518, 770))
net = m._runner.net
peaks = {}
def wrap(obj, name, label):
    f = getattr(obj, name)
    def g(*x, **y):
        base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        r = f(*x, **y); torch.cuda.synchronize()
        peaks[label] = (round(base / 2**20), round(torch.cuda.max_memory_allocated() / 2**20))
        return r
    setattr(obj, name, g)
wrap(net.vae, "encode", "encode"); wrap(net.dit, "forward", "dit"); wrap(net.vae, "decode", "decode")
for _ in range(2): m(*a, **k)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
m(*a, **k); torch.cuda.synchronize()
print(mode, "resident", round(b / 2**20), "call peak", round(torch.cuda.max_memory_allocated() / 2**20), "stages (base, peak) MiB", peaks)
