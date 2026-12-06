"""LOG 204 microbench + bit check: InstanceNorm + SiLU fused into the halo_conv prologue (`conv3(..., pre=stats)`)
against group_silu's normalize pass + conv3 (the LOG 203 path). fp16 channels-last, C = K = 48, fp32 bias, act none.
usage: mb2.py   (one line per shape: us per call, median of 7 x 20 calls; EQ = torch.equal)"""
import statistics

import torch

from fastforks.kernels import group_silu, halo_conv

dev = torch.device("cuda")
CL = torch.channels_last
EPS = 1e-5


def t_us(fn, n=20, rounds=7):
    for _ in range(3):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    r = []
    for _ in range(rounds):
        s.record()
        for _ in range(n):
            fn()
        e.record()
        e.synchronize()
        r.append(s.elapsed_time(e) * 1000 / n)
    return statistics.median(r)


norm = torch.nn.GroupNorm(48, 48, EPS).to(dev, torch.float16)
norm.weight.data.fill_(1)
norm.bias.data.zero_()
SHAPES = [(1, 504, 744, False), (1, 504, 744, True), (2, 504, 744, False), (2, 504, 744, True),
          (1, 252, 372, True), (1, 126, 186, True), (2, 37, 53, True), (3, 17, 25, False)]
torch.manual_seed(0)
for n, h, wd, has_res in SHAPES:
    x = (torch.randn(n, 48, h, wd, device=dev) * 3 + torch.randn(1, 48, 1, 1, device=dev) * 2).half()
    x = x.contiguous(memory_format=CL)
    w = (torch.randn(48, 48, 3, 3, device=dev) / (3 * 48**0.5)).half().contiguous(memory_format=CL)
    b = torch.randn(48, device=dev) * 0.1
    res = torch.randn(n, 48, h, wd, device=dev).half().contiguous(memory_format=CL) if has_res else None
    tag = f"{n}x48x{h}x{wd} {'res' if has_res else 'nores'}"

    def two_pass():
        return halo_conv.conv3(group_silu.group_silu(norm, x, inplace=False), w, b, res, 0, 0)

    def fused():
        return halo_conv.conv3(x, w, b, res, 0, 0, pre=group_silu.group_stats(x, 48, EPS))

    eq = torch.equal(two_pass(), fused())
    xn = group_silu.group_silu(norm, x, inplace=False)
    row = {
        "stats": t_us(lambda: group_silu.group_stats(x, 48, EPS)),
        "normalize": t_us(lambda: group_silu.group_silu(norm, x, inplace=False)),
        "conv": t_us(lambda: halo_conv.conv3(xn, w, b, res, 0, 0)),
        "two_pass": t_us(two_pass),
        "fused": t_us(fused),
    }
    print(f"{tag} EQ={eq} " + " ".join(f"{k}={v:.1f}" for k, v in row.items()), flush=True)
