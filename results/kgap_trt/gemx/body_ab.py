"""gem-x-body kernels: whole call and `r.body` alone (SOMA fit + pose + correctives + skinning) of the src on
PYTHONPATH (`SRC=` in env.sh picks a before worktree), soma_fit gate off and on. Saves outputs to NPZ; with REF.npz
also writes the max abs diff to it.
usage: body_ab.py OUT.jsonl TAG NPZ [REF.npz]  (inputs: speed_check boxes at 360x640 and 1080x1920)"""
import dataclasses
import json
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
import torch

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
out_path, tag, npz = sys.argv[1], sys.argv[2], sys.argv[3]
ref = dict(np.load(sys.argv[4])) if len(sys.argv) > 4 else None
src = fastforks.__file__
commit = subprocess.run(["git", "-C", src.rsplit("/src/", 1)[0], "rev-parse", "--short=9", "HEAD"],
                        capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", src.rsplit("/src/", 1)[0], "status", "--porcelain", "src"],
                            capture_output=True, text=True).stdout.strip())
m = fastforks.load("gem-x-body", mode="kernels", device="cuda")
r = m._runner
fit = r.body.fit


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
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return round((torch.cuda.max_memory_allocated() - resident) / 2**20, 1)


def arrays(o, prefix):
    out = {}
    for f in dataclasses.fields(o):
        v = getattr(o, f.name)
        if isinstance(v, torch.Tensor):
            out[f"{prefix}/{f.name}"] = v.float().cpu().numpy()
    return out


class S:
    height = width = 0


rows, saved = [], {}
with torch.inference_mode():
    for h, w in ((360, 640), (1080, 1920)):
        S.height, S.width = h, w
        args, kw = bench_inputs(m, S)
        for gate in (False, True):
            fit.fast = gate
            name = f"{h}x{w}/fit{int(gate)}"
            t0 = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            first_ms = round((time.perf_counter() - t0) * 1e3, 2)
            for _ in range(3):
                m(*args, **kw)
            p = peak(lambda: m(*args, **kw))
            ms = timeit(lambda: m(*args, **kw))
            saved.update(arrays(m(*args, **kw), name))
            captured = []
            body = r.body

            def grab(*a, body=body, **k):
                captured.append((a, k))
                return body(*a, **k)

            r.body = grab
            m(*args, **kw)
            r.body = body
            ba, bk = captured[0]
            for _ in range(3):
                body(*ba, **bk)
            body_ms, body_peak = timeit(lambda: body(*ba, **bk)), peak(lambda: body(*ba, **bk))
            row = {"tag": tag, "input": f"{h}x{w}", "fit_gate": gate, "call_ms": ms, "call_peak_mib": p,
                   "first_ms": first_ms, "body_ms": body_ms, "body_peak_mib": body_peak}
            if ref is not None:
                row["max_abs_diff_vs_ref"] = {k.rsplit("/", 1)[1]: float(f"{np.abs(saved[k] - ref[k]).max():.3g}")
                                              for k in saved if k.startswith(name) and saved[k].size}
            rows.append(row)
            print(json.dumps(row), flush=True)
np.savez(npz, **saved)
meta = {"commit": commit + ("+dirty" if dirty else ""), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "command": f"bash results/kgap_trt/ocr_v5rec/env.sh body results/kgap_trt/gemx/body_ab.py {' '.join(sys.argv[1:])}"}
with open(out_path, "a") as f:
    for row in rows:
        f.write(json.dumps({**meta, **row}) + "\n")
