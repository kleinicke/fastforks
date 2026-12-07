"""LOG 206 microbench: attn128 kernels against SDPA (PyTorch's flash kernel) on ben2's decoder census shapes
(ben2_glue/prof0.log): q [Lq, 1, 128], k = v slices of a packed [Lk, 1, 256] kv projection, as nn.MultiheadAttention.
us per call, median of 7 x 10 calls; errors (max / mean abs) against an fp32 SDPA reference.
usage: mb.py"""
import statistics

import torch
import torch.nn.functional as F

from fastforks.kernels import attn128

dev = torch.device("cuda")


def t_us(fn, n=10, rounds=7):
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
for lq, lk, b in [(16384, 5376, 1), (4096, 1344, 1), (1024, 336, 1), (256, 64, 1), (256, 276, 1), (16384, 5376, 2),
                  (100, 37, 2)]:
    for mag in (1.0, 3.0):
        qp = (torch.randn(lq, b, 128, device=dev) * mag).half()
        kv = (torch.randn(lk, b, 256, device=dev) * mag).half()
        q, k, v = qp.transpose(0, 1), kv[..., :128].transpose(0, 1), kv[..., 128:].transpose(0, 1)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        fns = {"sdpa": lambda: F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]}
        for kern in attn128.KERNELS:
            fns[kern] = lambda kern=kern: attn128.attention(q, k, v, kern)
        row, errs = {}, {}
        for name, fn in fns.items():
            d = (fn().float() - ref).abs()
            errs[name] = (d.max().item(), d.mean().item())
            row[name] = t_us(fn)
        gf = 4 * b * lq * lk * 128 / 1e9
        print(f"Lq{lq} Lk{lk} B{b} mag{mag} {gf:.2f}GF "
              + " ".join(f"{k}={v:.1f}us({gf / v * 1e3:.0f}TF)" for k, v in row.items())
              + " | err " + " ".join(f"{k}={m:.2e}/{a:.1e}" for k, (m, a) in errs.items()), flush=True)
