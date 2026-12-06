"""Microbench + bit check of halo_conv.conv3 (LOG 201) against the convs it replaces: order 0 vs conv_ops._conv_impl
(CUTLASS conv_fused, the library cfg and tile_cfg's), order 1 vs ops.gconv2. fp16 channels-last, 3x3 s1 p1.
usage: mb.py   (prints one line per shape / variant: us per call, median of 7 x 30 calls; EQ = torch.equal)"""
import statistics

import torch

from fastforks._optimize import conv_ops, ops
from fastforks.kernels import halo_conv

dev = torch.device("cuda")
CL = torch.channels_last


def t_us(fn, n=30, rounds=7):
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


SHAPES = [  # N, C, H, W, residual
    (16, 32, 64, 48, True),
    (16, 48, 64, 48, True), (16, 48, 64, 48, False), (16, 48, 96, 72, True),
    (16, 32, 64, 48, False), (16, 32, 96, 72, True), (1, 32, 270, 480, True), (3, 32, 61, 45, True),
]
VARIANTS = {32: [(4, 3)], 48: [(4, 3)]}  # mb.log's 8x1 / 4x2 / 6x2 rows: a build with all four tiles (dropped, slower)
torch.manual_seed(0)
for n, c, h, wd, has_res in SHAPES:
    x = torch.randn(n, c, h, wd, device=dev).half().contiguous(memory_format=CL)
    w = (torch.randn(c, c, 3, 3, device=dev) / (3 * c**0.5)).half().contiguous(memory_format=CL)
    b = (torch.randn(c, device=dev) * 0.1).half()
    res = torch.randn(n, c, h, wd, device=dev).half().contiguous(memory_format=CL) if has_res else None
    tag = f"{n}x{c}x{h}x{wd} {'res' if has_res else 'nores'}"
    for act in (1, 3):
        ref0 = conv_ops._conv_impl(x, w, b, res, (1, 1), (1, 1), act, -1, None)
        tc = conv_ops.tile_cfg(n * h * wd, c, c, 9, dev)
        ref0t = conv_ops._conv_impl(x, w, b, res, (1, 1), (1, 1), act, tc, None)
        eqs = []
        for wp in VARIANTS[c]:
            y = halo_conv.conv3(x, w, b, res, act, 0, warps=wp)
            eqs.append(f"o0w{wp}={torch.equal(y, ref0)}/{torch.equal(y, ref0t)}")
        line = f"BITS {tag} act{act} " + " ".join(eqs)
        if not has_res and c != 64:  # noqa: PLR2004
            ref1 = ops.gconv2(x, w, b, (1, 1), (1, 1), 1, act)
            for wp in VARIANTS[c]:
                y = halo_conv.conv3(x, w, b, None, act, 1, warps=wp)
                line += f" o1w{wp}={torch.equal(y, ref1)}"
            line += f" o0_vs_gconv2={torch.equal(ref0, ref1)}"
        d = (halo_conv.conv3(x, w, b, res, act, 0).float() - ref0.float()).abs().max().item()
        print(line, f"maxd={d:.3g}", flush=True)
    act = 1
    tc = conv_ops.tile_cfg(n * h * wd, c, c, 9, dev)
    row = {
        "cutlass": t_us(lambda: conv_ops._conv_impl(x, w, b, res, (1, 1), (1, 1), act, -1, None)),
        f"cutlass_cfg{tc}": t_us(lambda: conv_ops._conv_impl(x, w, b, res, (1, 1), (1, 1), act, tc, None)),
    }
    if not has_res:
        row["gconv2"] = t_us(lambda: ops.gconv2(x, w, b, (1, 1), (1, 1), 1, act))
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for wp in VARIANTS[c]:
        row[f"w{wp}"] = t_us(lambda wp=wp: halo_conv.conv3(x, w, b, res, act, 0, warps=wp))
        for k in ():
            row[f"w{wp}g{k}"] = t_us(
                lambda wp=wp, k=k: halo_conv.conv3(x, w, b, res, act, 0, warps=wp, ctas=k * sms)
            )
    mem_us = (x.numel() + (res.numel() if has_res else 0) + n * c * h * wd) * 2 / 448e9 * 1e6
    print(f"TIME {tag} floor~{mem_us:.1f}us " + " ".join(f"{k}={v:.1f}" for k, v in row.items()), flush=True)
