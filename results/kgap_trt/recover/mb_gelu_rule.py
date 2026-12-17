"""Microbench: dpt_fused erf-GELU fc1 GEMMs, tile config 0 (128x128) vs the rule's 2 (128x64), over ViT and ConvNeXt
shapes. us, median of 7 x 30 back-to-back calls (sustained); waves = 128x128 tiles / SMs."""

import torch

from fastforks.kernels import dpt_fused

dev = torch.device("cuda")
f = dpt_fused.load(dev)
torch.manual_seed(0)


def t(fn, n=30, r=7):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(r):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / n)
    return sorted(ts)[r // 2]


orig = f.gemm_cfg
shapes = [(m, 1024, 4096) for m in (577, 1025, 1370, 2740, 4096, 9216, 16384, 37000)]
shapes += [(m, 768, 3072) for m in (197, 1025, 4096, 16384, 32400)]
shapes += [(m, 1280, 5120) for m in (1025, 4096, 16384)]
shapes += [(m, 384, 1536) for m in (4096, 16384, 32400)]
shapes += [(m, 192, 768) for m in (8192, 32400, 65536)] + [(m, 96, 384) for m in (32400, 129600)]
for m, k, n in shapes:
    x = torch.randn(m, k, device=dev).half()
    w = (torch.randn(n, k, device=dev) / k**0.5).half()
    b = torch.randn(n, device=dev).half() * 0.1
    res = {}
    for cfg in (0, 2):
        f.gemm_cfg = lambda *_a, c=cfg: c
        res[cfg] = t(lambda: f.gemm(x, w, b, act=f.gelu))
    f.gemm_cfg = orig
    waves = -(-m // 128) * -(-n // 128) / f.sms
    print(f"M{m} K{k} N{n} waves {waves:.1f}: c0 {res[0]:.0f} c2 {res[2]:.0f} us  c0/c2 {res[0] / res[2]:.3f}",
          flush=True)
