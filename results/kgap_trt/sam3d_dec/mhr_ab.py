"""sam-3d-body-dinov3-h, src on PYTHONPATH (`SRC=` in env.sh picks a before worktree): load time, resident memory, first
call, warm call (median of 3 rounds x median of 5) and peak over resident, outputs to NPZ (with REF.npz: max abs diff).
Inputs: camera.png 1 person (box 0,62,335,510; the sam3d_l4l protocol, graph admission forced as there) and the
speed_check boxes at 360x640 (5 people).  usage: mhr_ab.py MODE OUT.jsonl TAG NPZ [REF.npz]"""
import dataclasses
import json
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
from PIL import Image

import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
mode, out_path, tag, npz = sys.argv[1:5]
ref = dict(np.load(sys.argv[5])) if len(sys.argv) > 5 else None
root = fastforks.__file__.rsplit("/src/", 1)[0]
git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
commit = git("rev-parse", "--short=9", "HEAD") + ("+dirty" if git("status", "--porcelain", "src") else "")
lgd.allows = lambda *a, **k: True
torch.cuda.synchronize()
t0 = time.perf_counter()
m = fastforks.load("sam-3d-body-dinov3-h", mode=mode, device="cuda")
torch.cuda.synchronize()
load_s = round(time.perf_counter() - t0, 2)
resident = round(torch.cuda.memory_allocated() / 2**20, 1)


def timeit(fn, rounds=3, reps=5):
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 3)


def peak(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return round((torch.cuda.max_memory_allocated() - base) / 2**20, 1)


img = np.repeat(np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))[..., None], 3, -1)
image = torch.from_numpy(img).permute(2, 0, 1).float().div(255).contiguous().cuda()
inputs = {"camera_1p": ((image,), {"boxes": torch.tensor([[0.0, 62.0, 335.0, 510.0]], device="cuda")})}


class S:
    height, width = 360, 640


inputs["bench_360x640"] = bench_inputs(m, S)
rows, saved = [], {}
with torch.inference_mode():
    for name, (args, kw) in inputs.items():
        call = lambda args=args, kw=kw: m(*args, **kw)  # noqa: E731
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        first_ms = round((time.perf_counter() - t) * 1e3, 1)
        for _ in range(3):
            call()
        p = peak(call)
        ms = timeit(call)
        o = call()
        for f in dataclasses.fields(o):
            v = getattr(o, f.name)
            if isinstance(v, torch.Tensor) and v.numel():
                saved[f"{name}/{f.name}"] = v.float().cpu().numpy()
        row = {"tag": tag, "mode": mode, "input": name, "people": int(len(kw["boxes"])), "load_s": load_s,
               "resident_mib": resident, "first_ms": first_ms, "call_ms": ms, "peak_over_resident_mib": p}
        if ref is not None:
            row["max_abs_diff_vs_ref"] = {k.split("/", 1)[1]: float(f"{np.abs(v - ref[k]).max():.3g}")
                                          for k, v in saved.items() if k.startswith(name + "/")}
        rows.append(row)
        print(json.dumps(row), flush=True)
np.savez(npz, **saved)
meta = {"commit": commit, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "command": f"bash results/kgap_trt/ocr_v5rec/env.sh mhr results/kgap_trt/sam3d_dec/mhr_ab.py {' '.join(sys.argv[1:])}"}
with open(out_path, "a") as f:
    for row in rows:
        f.write(json.dumps({**meta, **row}) + "\n")
