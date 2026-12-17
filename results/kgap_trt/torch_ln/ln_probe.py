"""torch_ln.layer_norm vs F.layer_norm (fp16 rows, fp16 affine): bit-equality on random rows of several widths and
magnitudes, and speed (CUDA events, median of 3 x 200 back-to-back calls, L2-warm input; graph: 50 calls in one CUDA
graph, GPU time without the Python launch cost) next to a copy of the input.
usage: ln_probe.py"""
import statistics

import torch
import torch.nn.functional as F

from fastforks.kernels import torch_ln

torch_ln.load(torch.device("cuda"))
g = torch.Generator(device="cuda").manual_seed(0)


def t(fn, reps=200):
    for _ in range(20):
        fn()
    meds = []
    for _ in range(3):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / reps * 1e3)
    return round(statistics.median(meds), 1)


def tg(fn, reps=50):  # GPU time without the Python launch cost: `reps` calls in one CUDA graph
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    return t(graph.replay, reps=10) / reps


bad = 0
for c in [*range(4, 300, 4), 384, 512, 640, 768, 1024, 1152, 1280, 1536, 2048, 2560, 3072, 4096]:
    for mag, off in ((1.0, 0.0), (30.0, 5.0), (300.0, -100.0)):
        x = (torch.randn(257, c, device="cuda", generator=g) * mag + off).half()
        w = torch.randn(c, device="cuda", generator=g).half()
        b = torch.randn(c, device="cuda", generator=g).half()
        for eps in (1e-5, 1e-6):
            want = F.layer_norm(x, (c,), w, b, eps)
            got = torch_ln.layer_norm(x, w, b, eps)
            if not torch.equal(want, got):
                bad += 1
                print("MISMATCH", c, mag, eps, (want.float() - got.float()).abs().max().item(), (want != got).sum().item())
print("bit-equality mismatches:", bad, flush=True)
for m, c in [(5184, 1024), (5184, 256), (4096, 768), (16384, 384), (1369, 1024), (4096, 1280), (2048, 1536), (65536, 256)]:
    x = (torch.randn(m, c, device="cuda", generator=g) * 3).half()
    w, b = torch.randn(c, device="cuda").half(), torch.randn(c, device="cuda").half()
    o = torch.empty_like(x)
    fns = {"torch": lambda: F.layer_norm(x, (c,), w, b, 1e-6), "torch_ln": lambda: torch_ln.layer_norm(x, w, b, 1e-6),
           "copy": lambda: o.copy_(x)}
    print(f"{m}x{c} " + " | ".join(f"{k} {t(f)} us (graph {tg(f):.1f})" for k, f in fns.items()), flush=True)
