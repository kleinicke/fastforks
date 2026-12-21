"""Prototype: PP-OCRv6 detector channels-last + Program.fvm_convs (depthwise 9x9 on fvm dwconv instead of the NCHW
ocr_levels kernel). usage: det_cl.py REF -> det / full before-after, det map diff, texts, profile with PROF=1."""
import os
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
ref = sys.argv[1]


def med(f, rounds=3, n=5, warm=3):
    for _ in range(warm):
        f()
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return statistics.median(meds) * 1e3


def prof(f, tag):
    from torch.profiler import ProfilerActivity, profile
    f(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        f(); torch.cuda.synchronize()
    agg = {}
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            a = agg.setdefault(e.name[:100], [0.0, 0]); a[0] += e.device_time / 1e3; a[1] += 1
    print(f"== {tag} kernel sum {sum(a[0] for a in agg.values()):.2f} ms")
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:20]:
        print(f"  {t:7.3f} {n:4d}x {k}")


m = fastforks.load(ref, mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
with torch.inference_mode():
    bgr = r._levels(img)
    page = R.det_input(bgr)
    out0 = m(img)[0]
    d0 = r._detect(page).float()
    t0 = (med(lambda: m(img)), med(lambda: r._detect(page)))
    if os.environ.get("PROF"):
        prof(lambda: r._detect(page), "before")
    net = r.det
    net.steps = [("depthwise_conv2d" if n == "depthwise9" else n, i, a, o) for n, i, a, o in net.steps]
    net.channels_last()
    print("fvm steps", net.fvm_convs())
    r.release_graphs()
    d1 = r._detect(page).float()
    out1 = m(img)[0]
    torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t1 = (med(lambda: m(img)), med(lambda: r._detect(page)))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    print(f"{ref} full/det before {t0[0]:.2f}/{t0[1]:.2f} ms -> after {t1[0]:.2f}/{t1[1]:.2f} (peak {peak:.0f} MiB)")
    print("det max|d|", (d0 - d1).abs().max().item(), "mean|d|", (d0 - d1).abs().mean().item(), "texts equal", out0.texts == out1.texts)
    if os.environ.get("PROF"):
        prof(lambda: r._detect(page), "after")
