"""O85: v5 CTC classifier GEMM [M,120]x[120,18385] (cuBLAS align1) vs N padded to 18392 (zero weights, -inf bias),
then softmax_best. Bitwise check of the logits and (p, k). usage: o85_fc_bench.py REF"""
import statistics
import sys
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks.kernels import ocr_levels

warnings.filterwarnings("ignore")
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
fc = m._runner.rec.head.fc
w, b = fc.weight.detach(), fc.bias.detach()
n, k = w.shape
npad = (n + 7) // 8 * 8
wp = torch.zeros(npad, k, dtype=w.dtype, device=w.device)
wp[:n] = w
bp = torch.full((npad,), -torch.inf, dtype=b.dtype, device=b.device)
bp[:n] = b
print(f"{sys.argv[1]}: fc {tuple(w.shape)} {w.dtype} -> {npad}")


def med(f, n=5, rounds=3, warm=3):
    for _ in range(warm):
        f()
    rs = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rs.append(statistics.median(ts))
    return statistics.median(rs) * 1e3


g = torch.Generator(device="cuda").manual_seed(0)
with torch.inference_mode():
    for rows in (6 * 347, 6 * 337, 4 * 391):
        x = (torch.randn(1, rows, k, device="cuda", generator=g) * 2).half()
        y0 = F.linear(x, w, b)
        y1 = F.linear(x, wp, bp)
        p0, k0 = ocr_levels.softmax_best(y0)
        p1, k1 = ocr_levels.softmax_best(y1)
        same = torch.equal(y0, y1[..., :n])
        t0 = med(lambda: F.linear(x, w, b))
        t1 = med(lambda: F.linear(x, wp, bp))
        s0 = med(lambda: ocr_levels.softmax_best(F.linear(x, w, b)))
        s1 = med(lambda: ocr_levels.softmax_best(F.linear(x, wp, bp)))
        print(f"rows {rows}: linear {t0:.3f} -> {t1:.3f} ms, linear+softmax_best {s0:.3f} -> {s1:.3f} ms; "
              f"logits bitwise {same}, k equal {torch.equal(k0, k1)}, p equal {torch.equal(p0, p1)} "
              f"(max diff {(p0 - p1).abs().max().item():.3g})", flush=True)
