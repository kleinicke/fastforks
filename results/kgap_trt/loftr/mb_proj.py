"""Microbench: which cuBLAS kernel the fine transformer's [T, 128] x [128, N] projections get (T = 25 M)."""
import sys

import torch
from torch.profiler import ProfilerActivity, profile

t = 25 * int(sys.argv[1])
x = torch.randn(t, 128, device="cuda").half()
w = torch.randn(128, 128, device="cuda").half()
w2 = torch.randn(2, 128, 128, device="cuda").half()
wcat = torch.randn(128, 256, device="cuda").half()
wv = torch.randn(128, 192, device="cuda").half()
bv = torch.randn(192, device="cuda").half()
w448 = torch.randn(128, 448, device="cuda").half()
b448 = torch.randn(448, device="cuda").half()
w320 = torch.randn(128, 320, device="cuda").half()
b320 = torch.randn(320, device="cuda").half()
o448 = x @ w448
c256 = torch.randn(t, 256, device="cuda").half()


def elu_view():
    v = o448.view(t, 8, 56)[..., :32]
    torch.nn.functional.elu_(v).add_(1)


cases = {
    "mm_448": lambda: x @ w448,
    "addmm_448": lambda: torch.addmm(b448, x, w448),
    "mm_320": lambda: x @ w320,
    "addmm_320": lambda: torch.addmm(b320, x, w320),
    "fill_col": lambda: o448.view(t, 8, 56)[..., 48].fill_(1),
    "elu_view32of56": elu_view,
    "elu_contig256": lambda: torch.nn.functional.elu_(c256).add_(1),
    "mm_wt_contig": lambda: x @ w,
    "mm_w.t()": lambda: x @ w.t(),
    "linear": lambda: torch.nn.functional.linear(x, w),
    "matmul_2CC": lambda: torch.matmul(x, w2),
    "mm_cat256": lambda: x @ wcat,
    "addmm_192": lambda: torch.addmm(bv, x, wv),
    "linear_192": lambda: torch.nn.functional.linear(x, wv.t().contiguous(), bv),
}
with torch.inference_mode():
    for name, fn in cases.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
        ev = [e for e in p.events() if e.device_type.name == "CUDA"]
        tot = sum(e.device_time for e in ev) / 5000
        print(f"{name:14s} {tot:.3f} ms  {ev[0].name[:90]}", flush=True)
