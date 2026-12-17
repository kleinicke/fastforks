"""gem-x-body stage times (synchronised wall timers around each stage; the timers add syncs).
usage: stages.py MODE H W"""
import collections
import json
import os
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import bench_inputs
from fastforks.pose.models.gemx import cuda as gcuda, host as ghost, soma as gsoma

warnings.filterwarnings("ignore")
mode, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load("gem-x-body", mode=mode, device="cuda")
r = m._runner
m._runner.body.fit.fast = os.environ.get("FIT") == "1"  # soma_fit gate
acc = collections.defaultdict(list)


def timed(name, fn):
    def wrap(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        acc[name].append(time.perf_counter() - t)
        return out
    return wrap


r._network = timed("network", r._network)
fit = r.body.fit
fit.rotations = timed("fit.rotations", fit.rotations)
fit.settle = timed("fit.settle", fit.settle)
r.body.fit = timed("fit(total)", fit)
gsoma.pose = timed("soma_pose", gsoma.pose)
gsoma.correctives = timed("correctives", gsoma.correctives)
gcuda.prepare = timed("crops", gcuda.prepare)
ghost.people = timed("people", ghost.people)
torch.linalg.svd = timed("svd", torch.linalg.svd)
body = r.body
r.body = timed("body(total)", body)


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
print("boxes", [a.shape for a in args if isinstance(a, torch.Tensor)], {k: getattr(v, "shape", v) for k, v in kw.items()})
with torch.inference_mode():
    for _ in range(4):
        m(*args, **kw)
    acc.clear()
    tot = []
    for _ in range(10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        m(*args, **kw)
        torch.cuda.synchronize()
        tot.append(time.perf_counter() - t)
calls = 10
print(json.dumps({"input": f"{h}x{w}", "total_ms": round(statistics.median(tot) * 1e3, 2),
                  **{k: [round(sum(v) / calls * 1e3, 2), len(v) // calls] for k, v in acc.items()}}))
