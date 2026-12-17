"""gem-x-body kernels: the folded one-query head (`model.FOLD_HEAD`, `net._Layer._folded`) against the plain layers,
head alone and whole call, plus the portable fp16 call's distance as the scale of the differences.
usage: head_ab.py OUT.jsonl  (inputs: speed_check boxes at 360x640 and 1080x1920)"""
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

warnings.filterwarnings("ignore")
out_path = sys.argv[1]
commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip())
rows = []
m = fastforks.load("gem-x-body", mode="kernels", device="cuda")
pose = m._runner.pose
layers = pose.head.layers


def fold(on):
    for layer in layers:
        layer.folded = on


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


def fields(o):
    if isinstance(o, dict):
        return {k: v for k, v in o.items() if isinstance(v, torch.Tensor)}
    return {f.name: getattr(o, f.name) for f in dataclasses.fields(o) if isinstance(getattr(o, f.name), torch.Tensor)}


def diff(a, b):
    return {k: float(f"{(a[k].float() - b[k].float()).abs().max().item():.3g}") for k in a if a[k].numel()}


class S:
    height = width = 0


outs = {}
with torch.inference_mode():
    for h, w in ((360, 640), (1080, 1920)):
        S.height, S.width = h, w
        args, kw = bench_inputs(m, S)
        captured = []
        orig = pose.head

        def grab(context, cliff, orig=orig):
            captured.append((context.clone(), cliff.clone()))
            return orig(context, cliff)

        pose.head = grab
        fold(False)
        m(*args, **kw)
        pose.head = orig
        context, cliff = captured[0]
        res = {}
        for on in (False, True):
            fold(on)
            for _ in range(4):
                orig(context, cliff)
            res[on] = (orig(context, cliff), timeit(lambda: orig(context, cliff)), peak(lambda: orig(context, cliff)))
        rows.append({"what": "head", "input": f"{h}x{w}", "crops": int(context.shape[0]), "tokens": int(context.shape[1]),
                     "plain_ms": res[False][1], "folded_ms": res[True][1], "plain_peak_mib": res[False][2],
                     "folded_peak_mib": res[True][2],
                     "max_abs_diff": diff(res[True][0]._asdict(), res[False][0]._asdict())})
        print(json.dumps(rows[-1]), flush=True)
        full = {}
        for on in (False, True):
            fold(on)
            t0 = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            first_ms = round((time.perf_counter() - t0) * 1e3, 2)
            for _ in range(3):
                m(*args, **kw)
            p = peak(lambda: m(*args, **kw))
            full[on] = (fields(m(*args, **kw)), timeit(lambda: m(*args, **kw)), p, first_ms, fields(m(*args, **kw)))
        outs[(h, w)] = (args, kw, full[False][0], full[True][0])
        rows.append({"what": "call", "input": f"{h}x{w}", "people": int(len(full[False][0]["boxes"])),
                     "plain_ms": full[False][1], "folded_ms": full[True][1], "plain_peak_mib": full[False][2],
                     "folded_peak_mib": full[True][2], "plain_first_ms": full[False][3],
                     "folded_first_ms": full[True][3], "folded_vs_plain": diff(full[True][0], full[False][0]),
                     "plain_vs_plain": diff(full[False][4], full[False][0])})
        print(json.dumps(rows[-1]), flush=True)
fold(True)
m = pose = layers = None  # free the kernels model before loading portable
torch.cuda.empty_cache()
p = fastforks.load("gem-x-body", mode="portable", device="cuda", dtype=torch.float16)
with torch.inference_mode():
    for (h, w), (args, kw, plain, folded) in outs.items():
        ref = fields(p(*args, **kw))
        rows.append({"what": "vs portable fp16", "input": f"{h}x{w}", "kernels_plain": diff(plain, ref),
                     "kernels_folded": diff(folded, ref)})
        print(json.dumps(rows[-1]), flush=True)
meta = {"commit": commit + ("+dirty" if dirty else ""), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "command": "bash results/kgap_trt/ocr_v5rec/env.sh head results/kgap_trt/gemx/head_ab.py " + out_path}
with open(out_path, "a") as f:
    for row in rows:
        f.write(json.dumps({**meta, **row}) + "\n")
