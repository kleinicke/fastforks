"""End-to-end A/B of cuDNN conv + bias plans in the metric3d decoder (base: separate bias add; new: `fuse_bias=True`).

usage: ab.py REF H W [B]
Kernels mode, bench inputs, eager; median of 7 x 5 calls, base / new twice in one process; GPU kernel time of one
call from torch.profiler; outputs compared bit for bit.
"""
import dataclasses, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.depth.models.metric3d import model as m3d
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1
from fastforks._core.patch import override
from fastforks.kernels import cudnn_hacc


def _unfused(self, x):
    return cudnn_hacc.conv_half_acc(x.half(), self.weight, self.bias, list(self.padding), list(self.stride))


CONVS = []


def setvar(var):
    for c in CONVS:
        override(c, m3d._hacc_forward if var == "new" else _unfused)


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


def leaves(o):
    if isinstance(o, torch.Tensor): yield o
    elif isinstance(o, dict):
        for v in o.values(): yield from leaves(v)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from leaves(v)
    elif dataclasses.is_dataclass(o):
        for f in dataclasses.fields(o): yield from leaves(getattr(o, f.name))
    elif hasattr(o, "__dict__"):
        for v in vars(o).values(): yield from leaves(v)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, bsz))
CONVS[:] = [c for c in m._runner.net.decoder.modules() if dict(getattr(type(c), "_fastforks_methods", ())).get("forward") is m3d._hacc_forward]
print("routed convs", len(CONVS), flush=True)
outs = {}
with torch.inference_mode():
    for var in ("base", "new", "base", "new"):
        setvar(var)
        call = lambda: m(*args, **kw)
        for _ in range(5): call()
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = med(call)
        g = gpu_ms(call)
        outs[var] = [t.clone() for t in leaves(call())]
        print("AB", json.dumps({"ref": ref, "input": f"{bsz}x{h}x{w}", "var": var, "ms": round(ms, 3), "gpu_ms": round(g, 3),
                                "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    a, b = outs["base"], outs["new"]
    eq = len(a) == len(b) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b))
    print("OUT_EQUAL", json.dumps({"ref": ref, "input": f"{bsz}x{h}x{w}", "n_tensors": len(a), "equal": eq}), flush=True)
