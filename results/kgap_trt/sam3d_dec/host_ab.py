"""The MLX runner's NumPy body model (`host.MHR`) of the src on PYTHONPATH, real SAM 3D Body weights, on the CPU:
build time, a full-mesh call and the keypoint-subset correctives for random parameters (B 1 and 3); saves outputs
to NPZ, with REF.npz prints the max abs diff.  usage: host_ab.py NPZ [REF.npz]"""
import json
import statistics
import sys
import time

import numpy as np
from pathlib import Path

from fastforks._core.checkpoint import load_state_dict
from fastforks.pose.models.sam3dbody import host

PATH = ("/home/florian/.cache/huggingface/hub/models--facebook--sam-3d-body-dinov3/snapshots/"
        "11aaa346c7204874a1cbafe3d39a979080b2c55a/assets/mhr_model.pt")
sd = {k: np.ascontiguousarray(v.numpy()) for k, v in load_state_dict(Path(PATH), strip="").items()}
t = time.perf_counter()
m = host.MHR(sd)
build_s = time.perf_counter() - t
sub = m.subset(np.arange(0, 18439, 13))
rng = np.random.default_rng(0)
out, res = {}, {"build_s": round(build_s, 3)}
for b in (1, 3):
    args = (rng.standard_normal((b, 45), dtype=np.float32), rng.standard_normal((b, 204), dtype=np.float32) * 0.3,
            np.zeros((b, 72), np.float32))
    joints = (np.concatenate((args[1], np.zeros((b, m.parameter_transform.shape[1] - 204), np.float32)), 1)
              @ m.parameter_transform.T).reshape(b, -1, 7)
    for name, fn in (("call", lambda: m(*args)[0]), ("correctives", lambda: m.correctives(joints)),
                     ("subset_correctives", lambda: sub.correctives(joints))):
        out[f"{name}{b}"] = fn()
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        res[f"{name}_ms_B{b}"] = round(statistics.median(ts) * 1e3, 3)
np.savez(sys.argv[1], **out)
if len(sys.argv) > 2:
    ref = np.load(sys.argv[2])
    res["max_abs_diff"] = {k: float(f"{np.abs(v - ref[k]).max():.3g}") for k, v in out.items()}
print(json.dumps(res))
