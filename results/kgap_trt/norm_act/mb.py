"""norm_act vs group_silu applies: bit-equality and GPU time (CUDA-graph replays of 20 calls, median of 7, us).
GroupNorm 32 groups (and one group per channel, waft's instance norm), random weights, batch 1 and 2. (mb_l2rule.log:
the dropped affine_silu_cl column too.)"""
import torch

from fastforks.kernels import group_silu as gs
from fastforks.kernels import norm_act as na

dev = torch.device("cuda")


def gpu_us(fn, n=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(n):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(7):
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / n)
    return sorted(ts)[3]


torch.manual_seed(0)
print(torch.cuda.get_device_name())
with torch.inference_mode():
    for n, c, h, w, g in ((1, 64, 512, 512, 32), (1, 128, 256, 256, 32), (1, 128, 128, 128, 32), (1, 256, 64, 64, 32),
                          (1, 512, 32, 32, 32), (1, 512, 16, 16, 32), (2, 320, 96, 96, 32), (1, 128, 96, 160, 128),
                          (1, 256, 135, 240, 32), (1, 512, 270, 480, 32)):
        x = (torch.randn(n, c, h, w, device=dev) * 3 + 0.5).half().contiguous(memory_format=torch.channels_last)
        norm = torch.nn.GroupNorm(g, c).to(dev).half()
        torch.nn.init.normal_(norm.weight)
        torch.nn.init.normal_(norm.bias)
        same = torch.equal(gs.group_silu(norm, x, inplace=False), na.group_silu(norm, x, inplace=False))
        y1, y2 = x.clone(), x.clone()
        gs.group_silu(norm, y1, inplace=True)
        na.group_silu(norm, y2, inplace=True)
        same &= torch.equal(y1, y2)
        t1 = gpu_us(lambda: gs.group_silu(norm, x, inplace=False))
        t2 = gpu_us(lambda: na.group_silu(norm, x, inplace=False))
        print(f"{n}x{c}x{h}x{w} g{g}: group_silu {t1:.1f} -> {t2:.1f} | "
              f"{'bit-equal' if same else 'DIFFER'}", flush=True)
