"""A/B of rt-monster++ kernels ReLU fusion (O26): base = the motion encoders / DispHead upstream forwards and the
standalone ReLU modules (separate passes, torch.cat); new = ReLU in the conv / InstanceNorm epilogues, encoder convs
writing their cat slices (`conv_ep_into`).

usage: ab.py REF H W
Two models in one process (base: `prepare_part(fuse_relu=False)` during its load), kernels mode, bench
inputs, eager (both sizes are above the graph limit); median of 7 x 5 calls, base / new twice; GPU kernel time of one
call (torch.profiler); peak = max allocated above the resident models; outputs compared (equal flag, max / mean px).
"""
import functools, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.stereo.models.rt_monster_plusplus.kernels import inference as ki
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
part = ki.prepare_part
ki.prepare_part = functools.partial(part, fuse_relu=False)
models = {"base": fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)}
ki.prepare_part = part
models["new"] = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
n_id = sum(isinstance(x, torch.nn.Identity) for x in models["new"]._runner.net.modules())
n_id0 = sum(isinstance(x, torch.nn.Identity) for x in models["base"]._runner.net.modules())
print("identity slots base / new", n_id0, n_id, flush=True)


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
    ev = p.key_averages()
    top = {e.key[:50]: round(e.device_time_total / 1e3, 3) for e in sorted(ev, key=lambda e: -e.device_time_total)[:12]}
    return sum(e.device_time_total for e in ev) / 1e3, top


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
args, kw = bench_inputs(models["base"], BenchSize(h, w, 1))
outs = {}
with torch.inference_mode():
    for var in ("base", "new", "base", "new"):
        m = models[var]
        call = lambda: m(*args, **kw).disparity
        for _ in range(5): call()
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        res = torch.cuda.memory_allocated()
        ms = med(call)
        g, top = gpu_ms(call)
        outs[var] = call().clone()
        print("AB", json.dumps({"ref": ref, "input": f"1x{h}x{w}", "var": var, "ms": round(ms, 3), "gpu_ms": round(g, 3),
                                "peak_alloc_mb": (torch.cuda.max_memory_allocated() - res) >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
        print("TOP", var, json.dumps(top), flush=True)
    d = (outs["base"] - outs["new"]).abs()
    print("OUT", json.dumps({"ref": ref, "input": f"1x{h}x{w}", "equal": torch.equal(outs["base"], outs["new"]),
                             "max_px": float(d.max()), "mean_px": float(d.mean())}), flush=True)
