"""gem-x-body: the soma_fit kernels (cuda.FAST_FIT) against the torch fit, alone and in the whole call.
usage: rot_ab.py OUT.jsonl  (kernels mode; inputs: speed_check boxes at 360x640 and 1080x1920)"""
import dataclasses
import json
import statistics
import subprocess
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import bench_inputs
from fastforks.kernels import soma_fit

warnings.filterwarnings("ignore")
out_path = sys.argv[1]
commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
rows = []
m = fastforks.load("gem-x-body", mode="kernels", device="cuda")
r = m._runner
fit = r.body.fit
print("soma_fit", soma_fit.load(torch.device("cuda")).tag)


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


class S:
    height = width = 0


with torch.inference_mode():
    for h, w in ((360, 640), (1080, 1920)):
        S.height, S.width = h, w
        args, kw = bench_inputs(m, S)
        captured = []
        orig = fit.rotations

        def grab(mesh, position, orig=orig):
            captured.append((mesh.clone(), position.clone()))
            return orig(mesh, position)

        fit.rotations = grab
        fit.fast = False
        ref_out = m(*args, **kw)
        fit.rotations = orig
        mesh, position = captured[0]
        res = {}
        for gate in (False, True):
            fit.fast = gate
            first = fit.rotations(mesh, position)  # first call
            for _ in range(3):
                fit.rotations(mesh, position)
            res[gate] = (fit.rotations(mesh, position), timeit(lambda: fit.rotations(mesh, position)),
                         peak(lambda: fit.rotations(mesh, position)))
        diff = (res[True][0] - res[False][0]).abs().max().item()
        rows.append({"what": "fit.rotations", "input": f"{h}x{w}", "rows": int(mesh.shape[0] * len(fit.inner)),
                     "torch_ms": res[False][1], "kernel_ms": res[True][1], "torch_peak_mib": res[False][2],
                     "kernel_peak_mib": res[True][2], "max_abs_diff": diff})
        print(json.dumps(rows[-1]), flush=True)
        # whole call
        full = {}
        for gate in (False, True):
            fit.fast = gate
            t0 = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            first_ms = round((time.perf_counter() - t0) * 1e3, 2)
            for _ in range(3):
                m(*args, **kw)
            p = peak(lambda: m(*args, **kw))
            full[gate] = (m(*args, **kw), timeit(lambda: m(*args, **kw)), p, first_ms)
        def fields(o):
            return {f.name: getattr(o, f.name) for f in dataclasses.fields(o) if isinstance(getattr(o, f.name), torch.Tensor)}

        on, off, ref = (fields(o) for o in (full[True][0], full[False][0], ref_out))
        d = {k: (on[k].float() - off[k].float()).abs().max().item() for k in on if on[k].numel()}
        rows.append({"what": "call", "input": f"{h}x{w}", "people": int(len(off["boxes"])),
                     "off_ms": full[False][1], "on_ms": full[True][1], "off_peak_mib": full[False][2],
                     "on_peak_mib": full[True][2], "off_first_ms": full[False][3], "on_first_ms": full[True][3],
                     "max_abs_diff": {k: float(f"{v:.3g}") for k, v in d.items()},
                     "off_vs_capture_ref": max((off[k].float() - ref[k].float()).abs().max().item() for k in ref
                                              if ref[k].numel())})
        print(json.dumps(rows[-1]), flush=True)
fit.fast = False
meta = {"commit": commit, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"), "command": "bash results/kgap_trt/ocr_v5rec/env.sh soma "
        "results/kgap_trt/gemx/rot_ab.py " + out_path, "soma_fit": soma_fit.load(torch.device("cuda")).tag}
with open(out_path, "a") as f:
    for row in rows:
        f.write(json.dumps({**meta, **row}) + "\n")
