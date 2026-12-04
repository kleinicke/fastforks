"""End-to-end A/B of rt-monster++ kernels BasicConv / BasicConv_IN (base: conv, norm kernel, separate LeakyReLU;
new: norm + LeakyReLU in one epilogue).

usage: ab.py REF H W
Kernels mode, bench inputs, eager (no CUDA graph); median of 7 x 5 calls, base / new twice in one process; GPU kernel
time of one call from torch.profiler; outputs compared (bit-equal flag + max / mean |diff| in px).
"""
import json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import base_type, override
from fastforks.stereo.models.rt_monster_plusplus.kernels import inference as ki
from fastforks.stereo.models.rt_monster_plusplus.net import submodule
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
mods = [x for x in m._runner.net.modules() if base_type(x) in (submodule.BasicConv, submodule.BasicConv_IN)]


def setvar(var):
    for x in mods:
        if var == "base":
            x.__class__ = base_type(x)
        else:
            override(x, ki._basic_conv_forward if base_type(x) is submodule.BasicConv else ki._basic_conv_in_forward)


def med(fn, n=7, k=5):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


def gpu_ms(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    return sum(e.device_time_total for e in p.key_averages()) / 1e3


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
args, kw = bench_inputs(m, BenchSize(h, w, 1))
outs = {}
print("modules", len(mods), flush=True)
with torch.inference_mode():
    for var in ("base", "new", "base", "new"):
        setvar(var)
        call = lambda: m(*args, **kw).disparity
        for _ in range(5): call()
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = med(call)
        g = gpu_ms(call)
        outs[var] = call().clone()
        print("AB", json.dumps({"ref": ref, "input": f"1x{h}x{w}", "var": var, "ms": round(ms, 3), "gpu_ms": round(g, 3),
                                "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    d = (outs["base"] - outs["new"]).abs()
    print("OUT", json.dumps({"ref": ref, "input": f"1x{h}x{w}", "equal": torch.equal(outs["base"], outs["new"]),
                             "max_px": float(d.max()), "mean_px": float(d.mean())}), flush=True)
