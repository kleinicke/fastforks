"""hitnet_conv on dilated convs: optimized-iterator configs (13 / 9 / 2) vs the analytic ones the fixed rule picks
(113 / 109 / 102). Part 1: bit-equality on random geometries (channels, kernel size, unequal dilation, padding, stride,
odd sizes, residual + act). Part 2: GPU us per call (CUDA graph of 20 calls, median of 7) on stereo-like shapes.
usage: fz.py"""
import random
import sys

import torch
import torch.nn.functional as F

from fastforks.kernels import hitnet_conv

sys.path.insert(0, "results/kgap_trt/dfine_relu")
from mb import gpu_us  # noqa: E402

dev = torch.device("cuda")
lib = hitnet_conv.load(dev)
CL = torch.channels_last
PAIRS = ((13, 113), (9, 109), (2, 102))
print(torch.cuda.get_device_name(), flush=True)


def call(cfg, x, wt, b, r, y, pad, st, dil, act):
    n, c, h, w = x.shape
    k, _, rr, ss = wt.shape
    return lib.lib.hitnet_conv(cfg, x.data_ptr(), wt.data_ptr(), n, h, w, c, k, rr, ss, *pad, *st, *dil, b.data_ptr(),
                               0 if r is None else r.data_ptr(), y.data_ptr(), act,
                               torch.cuda.current_stream().cuda_stream)


def case(n, c, k, h, w, rs, pad, st, dil, use_res, act):
    x = torch.randn(n, c, h, w, device=dev).half().contiguous(memory_format=CL)
    wt = (torch.randn(k, c, *rs, device=dev) / (c * rs[0] * rs[1]) ** 0.5).half().contiguous(memory_format=CL)
    b = (torch.randn(k, device=dev) * 0.1).half()
    ref = F.conv2d(x.float(), wt.float(), b.float(), st, pad, dil)
    r = torch.randn_like(ref).half().contiguous(memory_format=CL) if use_res else None
    return x, wt, b, r, ref


random.seed(0)
torch.manual_seed(0)
bad = 0
n_ok = 0
for i in range(300):
    c = random.choice((8, 16, 24, 32, 48, 64, 96, 128))
    k = random.choice((8, 16, 24, 32, 40, 64, 72, 128))
    rs = random.choice(((3, 3), (3, 3), (5, 5), (3, 5), (1, 3), (7, 7)))
    dil = (random.choice((1, 2, 3, 4, 8, 16)), random.choice((1, 2, 3, 4, 8)))
    if dil == (1, 1):
        dil = (2, 2)
    st = random.choice(((1, 1), (1, 1), (2, 2), (1, 2)))
    pad = (random.randint(0, dil[0] * (rs[0] // 2) + 1), random.randint(0, dil[1] * (rs[1] // 2) + 1))
    h, w = random.randint(dil[0] * (rs[0] - 1) + 1, 150), random.randint(dil[1] * (rs[1] - 1) + 1, 150)
    n = random.choice((1, 1, 2, 3))
    act = random.choice((0, 7))
    x, wt, b, r, ref = case(n, c, k, h, w, rs, pad, st, dil, random.random() < 0.5, act)
    outs = {}
    for a, z in PAIRS:
        for cfg in (a, z):
            y = torch.full_like(ref, float("nan")).half().contiguous(memory_format=CL)
            rc = call(cfg, x, wt, b, r, y, pad, st, dil, act)
            torch.cuda.synchronize()
            outs[cfg] = (rc, y)
        (ra, ya), (rz, yz) = outs[a], outs[z]
        eq = ra == rz and (ra != 0 or torch.equal(ya, yz))
        n_ok += eq
        if not eq or ra == 0 and ya.isnan().any():
            bad += 1
            print(f"MISMATCH {a}/{z}: n{n} c{c} k{k} {h}x{w} rs{rs} pad{pad} st{st} dil{dil} act{act} res{r is not None}"
                  f" rc {ra}/{rz} maxdiff {(ya.float() - yz.float()).abs().max().item() if ra == rz == 0 else '-'}",
                  flush=True)
print(f"bit-equality: {n_ok} pairs equal, {bad} mismatches", flush=True)

for h, w, c, k, d in ((544, 960, 32, 32, 2), (136, 240, 64, 64, 2), (136, 240, 128, 128, 2), (272, 480, 64, 64, 4),
                      (68, 120, 32, 32, 2), (1088, 1920, 32, 32, 4), (136, 240, 16, 16, 4)):
    x, wt, b, r, ref = case(1, c, k, h, w, (3, 3), (d, d), (1, 1), (d, d), True, 7)
    y = torch.empty_like(ref).half().contiguous(memory_format=CL)
    row = []
    for cfg in (-1, 13, 113, 9, 109, 8, 2, 102):
        if call(cfg, x, wt, b, r, y, (d, d), (1, 1), (d, d), 7):
            row.append(f"{cfg}: rc!=0")
            continue
        row.append(f"{cfg}: {gpu_us(lambda cfg=cfg: call(cfg, x, wt, b, r, y, (d, d), (1, 1), (d, d), 7)):.1f}")
    print(f"{h}x{w} C{c} K{k} d{d}: " + "  ".join(row), flush=True)
