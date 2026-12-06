"""`HitnetConv.conv` with the Python tile rule for dilated convs (optimized iterator) vs the library's own rule (cfg -1,
analytic iterator): bit-equality on random dilated geometries, all K widths (13 / 9 / 2 / 8 / 7 vs 113 / 109 / 102).
usage: fz2.py"""
import random

import torch

from fastforks.kernels import hitnet_conv

dev = torch.device("cuda")
lib = hitnet_conv.load(dev)
CL = torch.channels_last
print(torch.cuda.get_device_name(), lib._sms, "SMs", flush=True)
random.seed(1)
torch.manual_seed(1)
seen = {}
bad = 0
for i in range(400):
    c = random.choice((8, 16, 32, 48, 64, 128, 256))
    k = random.choice((8, 16, 24, 32, 40, 64, 72, 96, 128, 256))
    rs = random.choice(((3, 3), (3, 3), (5, 5), (3, 5), (1, 3)))
    dil = (random.choice((1, 2, 3, 4, 8)), random.choice((1, 2, 4)))
    if dil == (1, 1):
        dil = (2, 2)
    st = random.choice(((1, 1), (1, 1), (2, 2)))
    pad = (random.randint(0, dil[0] * (rs[0] // 2) + 1), random.randint(0, dil[1] * (rs[1] // 2) + 1))
    h = random.randint(dil[0] * (rs[0] - 1) + 1, random.choice((40, 120, 300)))
    w = random.randint(dil[1] * (rs[1] - 1) + 1, random.choice((40, 120, 300)))
    n = random.choice((1, 1, 2))
    act = random.choice((0, 7))
    x = torch.randn(n, c, h, w, device=dev).half().contiguous(memory_format=CL)
    wt = (torch.randn(k, c, *rs, device=dev) / (c * rs[0] * rs[1]) ** 0.5).half().contiguous(memory_format=CL)
    b = (torch.randn(k, device=dev) * 0.1).half()
    p = (h + 2 * pad[0] - dil[0] * (rs[0] - 1) - 1) // st[0] + 1
    q = (w + 2 * pad[1] - dil[1] * (rs[1] - 1) - 1) // st[1] + 1
    r = torch.randn(n, k, p, q, device=dev).half().contiguous(memory_format=CL) if random.random() < 0.5 else None
    y0 = torch.full((n, k, p, q), float("nan"), device=dev).half().contiguous(memory_format=CL)
    y1 = y0.clone()
    rc0 = lib.lib.hitnet_conv(-1, x.data_ptr(), wt.data_ptr(), n, h, w, c, k, *rs, *pad, *st, *dil, b.data_ptr(),
                              0 if r is None else r.data_ptr(), y0.data_ptr(), act,
                              torch.cuda.current_stream().cuda_stream)
    try:
        lib.conv(x, wt, b, r, y1, pad, st, dil, act)
        rc1 = 0
    except RuntimeError:
        rc1 = 1
    torch.cuda.synchronize()
    cfg = lib._cfg(n * p * q, k)
    seen[cfg] = seen.get(cfg, 0) + 1
    if (rc0 != 0) != (rc1 != 0) or rc0 == 0 and (not torch.equal(y0, y1) or y1.isnan().any()):
        bad += 1
        print(f"MISMATCH cfg {cfg}: n{n} c{c} k{k} {h}x{w} rs{rs} pad{pad} st{st} dil{dil} act{act} rc {rc0}/{rc1}",
              flush=True)
print(f"{400 - bad} equal, {bad} mismatches; cfgs used {dict(sorted(seen.items()))}", flush=True)
