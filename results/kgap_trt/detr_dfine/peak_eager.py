"""Activation peak of the kernels-mode call without CUDA graphs (the graph pool's size follows it): peak allocated
over the memory before the call, after 3 warm-ups; also the reserved memory of a graphs-on load after 5 calls.
usage: peak_eager.py TAG H W REF..."""
import json
import os
import subprocess
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
tag, h, w, refs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
for ref in refs:
    row = {"ref": ref, "tag": tag, "size": f"{h}x{w}"}
    for graphs in (False, True):
        torch.cuda.empty_cache()
        base_res = torch.cuda.memory_reserved()
        m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=graphs)
        args, kw = bench_inputs(m, BenchSize(h, w, 8))
        with torch.inference_mode():
            for _ in range(5):
                m(*args, **kw)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            m(*args, **kw)
            torch.cuda.synchronize()
        if graphs:
            row["graphs_reserved_mib"] = round((torch.cuda.memory_reserved() - base_res) / 2**20, 1)
        else:
            row["eager_peak_mib"] = round((torch.cuda.max_memory_allocated() - before) / 2**20, 1)
        del m
    row.update(commit=commit, src=os.environ.get("PYTHONPATH", "").rsplit(":", 1)[-1], gpu=torch.cuda.get_device_name(),
               date=time.strftime("%Y-%m-%d %H:%M"), command=" ".join(sys.argv))
    print(json.dumps(row), flush=True)
    with open(f"{root}/results/kgap_trt/detr_dfine/peak_eager.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
