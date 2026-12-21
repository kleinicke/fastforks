"""Microbench of waft-stereo-s's 48-channel 3x3 convs (LOG 203): the kernels path today (cuDNN hacc + affine_act8
residual pass, or the cutlass_conv narrow kernel) vs halo_conv.conv3 (order 0, act 0). us per call, median of 7 x 20.
Error vs a float32 conv of the same fp16 inputs (max / mean abs). usage: mb.py"""
import statistics

import torch
from torch import nn

from fastforks.kernels import halo_conv
from fastforks.shared import cnn_kernels as ck

dev = torch.device("cuda")
CL = torch.channels_last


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


torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1)).to(dev)
ck.prepare_generic(net, dev)
ck.fuse_narrow(net, 48)
m = net[0]
b16 = m._bias32.half()
for n, h, w in ((1, 504, 744), (2, 504, 744), (1, 252, 372), (1, 126, 186)):
    x = torch.randn(n, 48, h, w, device=dev).half().contiguous(memory_format=CL)
    r = torch.randn(n, 48, h, w, device=dev).half().contiguous(memory_format=CL)
    ref = torch.nn.functional.conv2d(x.float(), m.weight.float(), m._bias32, padding=1)
    for res in (None, r):
        tag = f"{n}x48x{h}x{w} {'res' if res is not None else 'nores'}"
        refr = ref if res is None else ref + res.float()
        rows = {"hacc+ep": lambda res=res: ck.epilogue(ck.conv_raw(m, x), None, m._bias32, 0, res)}
        if n == 1 and res is None:
            rows["cutlass_narrow"] = lambda: ck.conv_fused(m, x, None, m._bias32, 0)
        rows["halo"] = lambda res=res: halo_conv.conv3(x, m.weight, b16, res, 0, 0)
        rows["halo32"] = lambda res=res: halo_conv.conv3(x, m.weight, m._bias32, res, 0, 0)
        line = []
        if n == 1 and res is None:
            line.append(f"EQ32_vs_narrow={torch.equal(rows['halo32'](), rows['cutlass_narrow']())}")
        for k, f in rows.items():
            y = f().float()
            d = (y - refr).abs()
            line.append(f"{k}={t_us(f):.1f}us err={d.max().item():.3g}/{d.mean().item():.2e}")
        print(tag, " ".join(line), flush=True)
