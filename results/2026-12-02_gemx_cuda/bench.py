"""GEM-X Body Pose on CUDA: speed, peak memory and deviation from the golden, one configuration per process.

    python bench.py MODE DTYPE [--compile] [--people N] [--runs N] [--profile]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from fastforks import pose

IMAGE = "/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/lib/python3.12/site-packages/skimage/data/camera.png"
GOLDEN = "/home/florian/projects/experiments/017-fastforks-lib/golden/gem-x-body@1.npz"
BOX = [0.0, 62.0, 335.0, 510.0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("dtype")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--people", type=int, default=1)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    img = np.asarray(Image.open(IMAGE).convert("RGB"))
    boxes = np.array([BOX] * a.people, np.float32)
    gold = np.load(GOLDEN)
    t0 = time.perf_counter()
    m = pose.load("gem-x-body@1", mode=a.mode, device="cuda", dtype=a.dtype)
    if a.compile:
        m.compile()
    torch.cuda.synchronize()
    load = time.perf_counter() - t0
    after_load = torch.cuda.memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    r = m(img, boxes=boxes)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    for _ in range(3):
        m(img, boxes=boxes)
    torch.cuda.synchronize()
    times = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        m(img, boxes=boxes)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    dev = {}
    for k in ("keypoints", "keypoints_3d", "vertices", "translation", "shape_params", "scale_params", "joint_rotations"):
        d = np.abs(np.asarray(getattr(r, k).cpu() if hasattr(getattr(r, k), "cpu") else getattr(r, k))[0] - gold[k][0])
        dev[k] = [float(d.mean()), float(np.percentile(d, 99)), float(d.max())]
    out = {
        "mode": a.mode, "dtype": a.dtype, "compile": a.compile, "people": a.people,
        "median_ms": statistics.median(times), "min_ms": min(times), "first_call_s": first, "load_s": load,
        "weights_MiB": after_load, "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20, "deviation_mean_p99_max": dev,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
    }
    print(json.dumps(out))
    if a.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            m(img, boxes=boxes)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=50))


if __name__ == "__main__":
    main()
