"""Accuracy of the LOG 200 A/B outputs against fp32 portable on the same inputs (bench input + 2 random pairs, as in
ab.py). Reads ~/.cache/ff_r5_tmp/fs_dwln/{before,after}_*.pt. usage: acc.py H W REF"""
import json
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
h, w, ref = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
raw = "/home/florian/.cache/ff_r5_tmp/fs_dwln"
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
m = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
args, kw = bench_inputs(m, BenchSize(h, w, 8))
g = torch.Generator(device="cuda").manual_seed(1)
rnd = [[torch.rand(a.shape, generator=g, device="cuda").to(a.dtype) if a.is_floating_point() else a for a in args] for _ in range(2)]
with torch.inference_mode():
    gt = [m(*args, **kw).flow.cpu()] + [m(*e, **kw).flow.cpu() for e in rnd]
for tag in ("card", "fvm_conv+cutlass_conv+fastbb"):
    row = {"ref": ref, "input": f"{h}x{w}", "path": tag, "vs": "fp32 portable", "gpu": torch.cuda.get_device_name(),
           "date": time.strftime("%Y-%m-%d %H:%M")}
    for label in ("before", "after"):
        outs = torch.load(f"{raw}/{label}_{ref}_{tag}_{h}x{w}.pt")
        row[label] = [f"mean {(o - t).abs().mean().item():.4e} max {(o - t).abs().max().item():.3e}" for o, t in zip(outs, gt)]
    print(json.dumps(row), flush=True)
