"""span-x2 large errors: portable float16 vs float32, and per-module max |activation| of the float32 network.
usage: diag2.py REF H W"""
import sys

import torch

import fastforks
from fastforks._core.bench import synthetic_image

ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
img = synthetic_image(h, w, torch.device("cuda"))
print("input range", float(img.min()), float(img.max()), tuple(img.shape))
with torch.inference_mode():
    m32 = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
    net = m32._runner.net if hasattr(m32, "_runner") else None
    r = m32(img).image.float()
    for dt in ("float16",):
        o = fastforks.load(ref, mode="portable", device="cuda", dtype=dt)(img).image.float()
        e = (o - r).abs()
        print("portable", dt, "|err|>0.1", int((e > 0.1).sum()), "max", float(e.max()))
    o = fastforks.load(ref, mode="kernels", device="cuda")(img).image.float()
    e = (o - r).abs()
    print("kernels |err|>0.1", int((e > 0.1).sum()))
    bad = (e > 0.1).nonzero()
    print("bad pixel examples (n,c,y,x):", bad[:5].tolist(), "fp32 vals", r[e > 0.1][:5].tolist(), "kernels", o[e > 0.1][:5].tolist())
