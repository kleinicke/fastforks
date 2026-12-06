"""A/B of the kernels-mode detection call (graphs on): wall time per protocol (first call, 3 warm-ups, peak reset,
median of 3 rounds x median of 5) on the bench input, peak memory over resident, and the outputs on 8 COCO val images
(threshold 0.05, graph replay and eager) saved for a bit-equality check.
usage: [ABPATCH=python-code] ab_post.py TAG OUTDIR H W REF... (ABPATCH runs before the loads: a probe switch)"""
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
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
tag, outdir, h, w, refs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
coco = "/home/florian/projects/data/coco/val2017"
names = sorted(os.listdir(coco))[:8]
imgs = [torch.from_numpy(np.asarray(Image.open(f"{coco}/{n}").convert("RGB"))).permute(2, 0, 1)[None].float().div(255).cuda()
        for n in names]


def flat(o):
    """Every tensor of a (nested) output, on the CPU."""
    if isinstance(o, torch.Tensor):
        return o.cpu()
    if isinstance(o, dict):
        return {k: flat(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [flat(v) for v in o]
    if hasattr(o, "__dict__"):
        return {k: flat(v) for k, v in vars(o).items()}
    return o


def wall(fn):
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 3)


exec(os.environ.get("ABPATCH", ""))  # noqa: S102 - probe switch from the command line
for ref in refs:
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
        ms = wall(lambda: m(*args, **kw))
        peak = torch.cuda.max_memory_allocated() - resident
        outs = {}
        for i, im in enumerate(imgs):
            for _ in range(4):  # same shape 4x: the graph is captured by then
                d = m(im, score_threshold=0.05)
            outs[f"g{i}"] = flat(d)
            outs[f"e{i}"] = flat(m._runner.detect_batch(im, 0.05))  # outside the call: eager
    torch.save(outs, f"{outdir}/{ref}_{tag}.pt")
    row = {"ref": ref, "tag": tag, "size": f"{h}x{w}", "ms": ms, "first_s": round(first, 3),
           "peak_over_resident_mib": round(peak / 2**20, 1), "resident_mib": round(resident / 2**20, 1),
           "commit": commit, "src": os.environ.get("PYTHONPATH", "").rsplit(":", 1)[-1], "gpu": torch.cuda.get_device_name(),
           "date": time.strftime("%Y-%m-%d %H:%M"), "patch": os.environ.get("ABPATCH", ""), "command": " ".join(sys.argv)}
    print(json.dumps(row), flush=True)
    with open(f"{root}/results/kgap_trt/detr_dfine/ab_post.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del m
    torch.cuda.empty_cache()
