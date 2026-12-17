"""swin_v1.fast with `norm=window_norm` (fused: LayerNorm into windows, residual add inside norm2) vs the modules'
LayerNorms (base), same model instance, kernels mode; speed, peak over resident, output diff.
usage: ab.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")


def med(f, n=100, reps=7, warm=10):
    for _ in range(warm): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / n * 1e3)
    return round(statistics.median(ts), 3)


def tensors(o):
    if isinstance(o, torch.Tensor): return [o]
    if isinstance(o, dict): return [t for v in o.values() for t in tensors(v)]
    if isinstance(o, (list, tuple)): return [t for v in o for t in tensors(v)]
    if hasattr(o, "__array__") and not isinstance(o, (str, bytes)):
        import numpy as np
        a = np.asarray(o)
        return [torch.from_numpy(a.astype(np.float32))] if a.dtype.kind in "fiub" else []
    if hasattr(o, "__dict__"): return [t for v in vars(o).values() for t in tensors(v)]
    return []


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    r = m._runner
    blocks = [b for b in r.net.modules() if hasattr(b, "_fast_norm")]
    lib = blocks[0]._fast_norm
    def setv(v):
        for b in blocks: b._fast_norm = lib if v == "fused" else None
        m.release_graphs()
    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    n = 20 if H * W >= 1000 * 1000 else 100
    res, outs = {}, {}
    with torch.inference_mode():
        for v in ("base", "fused", "base", "fused"):
            setv(v)
            res.setdefault(f"{v}_ms", []).append(med(lambda: m(*args, **kw), n=n))
            gc.collect(); torch.cuda.synchronize(); s = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            outs[v] = [t.float().cpu().clone() for t in tensors(m(*args, **kw))]; torch.cuda.synchronize()
            res.setdefault(f"{v}_peak_over_resident_mb", []).append(round((torch.cuda.max_memory_allocated() - s) / 2**20, 1))
    d = [(a - b).abs() for a, b in zip(outs["base"], outs["fused"])]
    agree = dict(max_diff=max(float(x.max()) for x in d), mean_diff=sum(float(x.mean()) for x in d) / len(d), blocks=len(blocks), lib=lib is not None)
    print("AB", json.dumps(dict(ref=ref, size=hw, res=res, agree=agree, **meta)), flush=True)
    del m, r, blocks; gc.collect(); torch.cuda.empty_cache()
