"""A/B of the DETR / R-CNN kernels input step and stem pool.

usage: ab_input.py REF H W
- base: portable `prepare` + PyTorch's `max_pool2d` (with int64 indices)
- pool: `fvm_conv` maxpool (`FusedConvs.max_pool`)
- input+pool (DETR only): plus `detr_ops.prepare` + one normalising launch
Kernels mode, bench inputs, median of 7 x 5 calls, order base / new... twice in one process.
"""
import json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.detection import _convs
from fastforks.detection.models.detr import model as dm
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NEW_IN, NEW_POOL = dm.Kernels._input, _convs.FusedConvs.max_pool
detr = ref.startswith("detr")
VARS = ("base", "pool", "input+pool") if detr else ("base", "pool")


def setvar(var):
    _convs.FusedConvs.max_pool = _convs.Convs.max_pool if var == "base" else NEW_POOL
    dm.Kernels._input = NEW_IN if var == "input+pool" else dm.Portable._input


def med(fn, n=7, k=5):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
outs = {}
with torch.inference_mode():
    for var in VARS + VARS:
        setvar(var)
        for _ in range(5): m(*args, **kw)
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = med(lambda: m(*args, **kw))
        o = m(*args, **kw); outs[var] = o
        print("AB", json.dumps({"ref": ref, "input": f"{h}x{w}", "var": var, "ms": round(ms, 3),
                                "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20, "n_det": int(o.scores.numel()),
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    if detr:
        seen = {}
        def grab(self, image):
            seen["r"], seen["img"] = self, image
            return NEW_IN(self, image)
        dm.Kernels._input = grab; m(*args, **kw)
        xb = dm.Portable._input(seen["r"], seen["img"]).half(); xn = NEW_IN(seen["r"], seen["img"])
        d = (xb.float() - xn.float()).abs()
        print("INPUT_DIFF", json.dumps({"ref": ref, "input": f"{h}x{w}", "shape": list(xn.shape), "max": d.max().item(), "mean": d.mean().item(),
                                        "new_dtype": str(xn.dtype), "channels_last": xn.is_contiguous(memory_format=torch.channels_last)}))
    a = outs["base"]
    for var in VARS[1:]:
        b = outs[var]; n = min(a.scores.numel(), b.scores.numel())
        print("OUT_DIFF", json.dumps({"ref": ref, "input": f"{h}x{w}", "var": var, "n_det": [a.scores.numel(), b.scores.numel()],
                                      "score_max": (a.scores[:n] - b.scores[:n]).abs().max().item() if n else 0,
                                      "box_max": (a.boxes[:n] - b.boxes[:n]).abs().max().item() if n else 0,
                                      "labels_equal": bool((a.labels[:n] == b.labels[:n]).all()) if n else True}))
