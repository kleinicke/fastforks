"""cProfile of the kernels dense net on a tiny input (host cost only). Capped unit, GPU lock."""

import cProfile
import pstats

import torch

import fastforks.matching as task

m = task.load("xfeat", mode="kernels", device="cuda")
net = m._runner.net.xfeat.net  # noqa: SLF001
print(type(net), type(getattr(net, "module", None)))
with torch.inference_mode():
    x = torch.rand(1, 1, 64, 64, device="cuda")
    for _ in range(20):
        net(x)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(200):
        net(x)
    torch.cuda.synchronize()
    pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(30)
