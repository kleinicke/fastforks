"""gem-x-body portable float32 on the CPU: outputs of the src on PYTHONPATH at 360x640 (speed_check boxes), saved to
NPZ; with REF.npz prints the max abs diff to it.  usage: cpu_ab.py NPZ [REF.npz]"""
import dataclasses
import json
import sys
import warnings

import numpy as np
import torch

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
m = fastforks.load("gem-x-body", mode="portable", device="cpu")


class S:
    height, width = 360, 640


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    o = m(*args, **kw)
out = {f.name: getattr(o, f.name).float().numpy() for f in dataclasses.fields(o)
       if isinstance(getattr(o, f.name), torch.Tensor)}
np.savez(sys.argv[1], **out)
if len(sys.argv) > 2:
    ref = np.load(sys.argv[2])
    print(json.dumps({k: float(f"{np.abs(v - ref[k]).max():.3g}") for k, v in out.items() if v.size}))
