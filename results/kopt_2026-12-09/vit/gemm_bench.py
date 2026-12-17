"""Fused CUTLASS token GEMM (`conv_ops.lin`, fused path) vs cuBLAS F.linear + torch epilogue (fp16 accumulate).

Per (rows, K, N, epilogue): GPU time per call from a CUDA graph of 20 calls (no launch cost), and eager time per call
(200 back-to-back calls, CUDA events: includes launch cost when the GPU is faster than the host). Median of 5.
"""
import json
import statistics
import sys

import torch

from fastforks._core.half import fp16_accumulate
from fastforks._optimize import conv_ops

torch.manual_seed(0)
dev = torch.device("cuda")
WIDTHS = {"S": (384, 1536), "B": (768, 3072), "L": (1024, 4096), "so400m": (1152, 4304), "H": (1280, 5120)}
ROWS = [int(r) for r in sys.argv[1].split(",")] if len(sys.argv) > 1 else [197, 257, 577, 729, 785, 1025, 1370, 2048, 3136, 4096, 8192]


def fused(x, w4, b, res, act):
    conv_ops.LIN_MIN_WORK = 1 << 62  # never the res dispatch
    try:
        return conv_ops.lin(x, w4, b, res, act)
    finally:
        conv_ops.LIN_MIN_WORK = SAVED


def cublas(x, w4, b, res, act):
    return conv_ops._lin_cublas(x, w4, b, res, act)


SAVED = conv_ops.LIN_MIN_WORK


def t_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    out = []
    for _ in range(5):
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); e.record(); e.synchronize()
        out.append(a.elapsed_time(e) * 1e3 / 20)
    return statistics.median(out)


def t_eager(fn):
    for _ in range(10):
        fn()
    out = []
    for _ in range(5):
        torch.cuda.synchronize()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(200):
            fn()
        e.record(); e.synchronize()
        out.append(a.elapsed_time(e) * 1e3 / 200)
    return statistics.median(out)


with torch.inference_mode(), fp16_accumulate():
    for name, (c, hid) in WIDTHS.items():
        for kind, k, n, act, has_res in (("qkv", c, 3 * c, 0, False), ("fc1", c, hid, 5, False), ("proj", c, c, 0, True), ("fc2", hid, c, 0, True)):
            w4 = (torch.randn(n, k, 1, 1, device=dev) * k**-0.5).half().contiguous(memory_format=torch.channels_last)
            b = torch.randn(n, device=dev).half()
            for m in ROWS:
                x = torch.randn(m, k, device=dev).half()
                res = torch.randn(m, n, device=dev).half() if has_res else None
                f = lambda: fused(x, w4, b, res, act)  # noqa: E731
                cb = lambda: cublas(x, w4, b, res, act)  # noqa: E731
                d = (f() - cb()).abs().max().item()
                row = {"w": name, "gemm": kind, "rows": m, "k": k, "n": n,
                       "fused_gpu_us": round(t_graph(f), 2), "cublas_gpu_us": round(t_graph(cb), 2),
                       "fused_eager_us": round(t_eager(f), 2), "cublas_eager_us": round(t_eager(cb), 2), "maxdiff": d}
                print(json.dumps(row), flush=True)
