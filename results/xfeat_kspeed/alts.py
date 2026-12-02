"""Alternatives for XFeat's slow IEEE-FP32 3x3 convs (64/128 channels, stride 1): time, workspace, error vs FP64.

    python results/xfeat_kspeed/alts.py [--bench-first]

Run with and without TORCH_CUDNN_V8_API_DISABLED=1 (legacy cuDNN heuristics). Capped unit, GPU lock.
"""

from __future__ import annotations

import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

GEOMS = [(64, 96, 128), (64, 48, 64), (128, 24, 32)]


def timed(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def ws(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base - y.numel() * 4) / 2**20, y


def im2col(x, w):
    c, h, wd = x.shape[1:]
    cols = F.unfold(x, 3, padding=1)  # [1, C*9, HW]
    return (w.reshape(w.shape[0], -1) @ cols[0]).reshape(1, -1, h, wd)


def main() -> None:
    bench_first = "--bench-first" in sys.argv
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    legacy = os.environ.get("TORCH_CUDNN_V8_API_DISABLED", "") == "1"
    for c, h, w in GEOMS:
        x = torch.randn(1, c, h, w, device="cuda").relu()
        wt = torch.randn(c, c, 3, 3, device="cuda") * (2 / (9 * c)) ** 0.5
        ref = F.conv2d(x.double().cpu(), wt.double().cpu(), padding=1)
        methods = {
            "ieee": ({"allow_tf32": False, "benchmark": False}, lambda: F.conv2d(x, wt, padding=1)),
            "ieee_bench": ({"allow_tf32": False, "benchmark": True}, lambda: F.conv2d(x, wt, padding=1)),
            "tf32": ({"allow_tf32": True, "benchmark": False}, lambda: F.conv2d(x, wt, padding=1)),
            "im2col_mm": ({"allow_tf32": False, "benchmark": False}, lambda: im2col(x, wt)),
        }
        xcl, wcl = x.to(memory_format=torch.channels_last), wt.to(memory_format=torch.channels_last)
        methods["ieee_nhwc"] = ({"allow_tf32": False, "benchmark": False}, lambda: F.conv2d(xcl, wcl, padding=1))
        order = list(methods)
        if bench_first:
            order.remove("ieee_bench")
            order.insert(0, "ieee_bench")
        row = {"geom": [c, h, w], "legacy": legacy, "bench_first": bench_first}
        for k in order:
            fl, f = methods[k]
            with torch.backends.cudnn.flags(enabled=True, deterministic=False, **fl), torch.inference_mode():
                ms = timed(f)
                mb, y = ws(f)
            err = (y.double().cpu() - ref).abs()
            row[k] = {"ms": round(ms, 4), "ws_mb": round(mb, 1), "max_err": float(err.max()),
                      "rel": float(err.max() / ref.abs().max())}
        print(json.dumps(row))


if __name__ == "__main__":
    main()
