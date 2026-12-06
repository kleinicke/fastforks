"""A/B of torch_resize (`pil_cl`, uint8 input) in the RT-DETR-family kernels call (graphs on, `allows` patched on both
sides): per ref, off then on in one process. Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5 on the uint8 bench input, peak over resident; detections of 4 uint8 COCO images (own sizes, threshold
0.05, graph and eager, 3 calls each) compared bit for bit. usage: ab.py H W REF..."""
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
from PIL import Image

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
h, w, refs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
coco = "/home/florian/projects/data/coco/val2017"
imgs = [torch.from_numpy(np.asarray(Image.open(f"{coco}/{n}").convert("RGB"))).permute(2, 0, 1)[None].contiguous().cuda()
        for n in sorted(os.listdir(coco))[:4]]
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on


def flat(o):
    if isinstance(o, torch.Tensor):
        return [o.cpu()]
    if isinstance(o, dict):
        return [t for v in o.values() for t in flat(v)]
    if isinstance(o, (list, tuple)):
        return [t for v in o for t in flat(v)]
    if hasattr(o, "__dict__"):
        return flat(vars(o))
    return []


def run(ref, on):
    _c.ModelCard.kernel_libs_on = (lambda s, d: (*_o(s, d), "torch_resize")) if on else _o
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w, 8))
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        t = time.perf_counter()
        m(*args, **kw)
        torch.cuda.synchronize()
        first = time.perf_counter() - t
        for _ in range(3):
            m(*args, **kw)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        meds = []
        for _ in range(3):
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                m(*args, **kw)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            meds.append(statistics.median(ts))
        peak = torch.cuda.max_memory_allocated() - resident
        outs = flat(m(*args, **kw))
        for im in imgs:
            for _ in range(4):
                outs += flat(m(im, score_threshold=0.05))
    row = {"ref": ref, "torch_resize": on, "input": f"{h}x{w}", "dtype": str(args[0].dtype), "ms": round(statistics.median(meds) * 1e3, 3),
           "rounds": [round(v * 1e3, 3) for v in meds], "first_s": round(first, 3),
           "peak_over_resident_mib": round(peak / 2**20, 1), "resident_mib": round(resident / 2**20, 1), "commit": commit,
           "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
    print(json.dumps(row), flush=True)
    with open(f"{root}/results/kgap_trt/detr_pre/ab.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del m
    torch.cuda.empty_cache()
    return outs


for ref in refs:
    off, on = run(ref, False), run(ref, True)
    same = len(off) == len(on) and all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(off, on))
    print(ref, "outputs bit-equal" if same else "OUTPUTS DIFFER", len(off), flush=True)
