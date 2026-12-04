"""MoGe kernels: ConvStacks with separate `_pad` copy passes (base) vs pad_conv padded epilogue stores (new), one
process, A B A B. usage: ab.py REF ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import pad_conv

warnings.filterwarnings("ignore")
H, W = 720, 1280


def setv(m, v):
    r = m._runner
    pk = pad_conv.load(torch.device("cuda")) if v == "new" else None
    for s in (r.neck, *r.heads.values()):
        s.pk = pk
    m.release_graphs()


def med(f, n=15, warm=4):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def tensors(o):
    if isinstance(o, torch.Tensor): return [o]
    if dataclasses.is_dataclass(o): o = [getattr(o, f.name) for f in dataclasses.fields(o)]
    if isinstance(o, dict): o = list(o.values())
    if isinstance(o, (list, tuple)): return [t for x in o for t in tensors(x)]
    return []


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    res, outs = {}, {}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new"):
            setv(m, v)
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); s = torch.cuda.memory_allocated()
            o = m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
            outs.setdefault(v, [t.float().clone() for t in tensors(o)])
    diff = [dict(shape=list(a.shape), max_abs=float((a - b).abs().nan_to_num().max()), equal=bool(torch.equal(a.nan_to_num(), b.nan_to_num())))
            for a, b in zip(outs["base"], outs["new"]) if a.numel()]
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, new_vs_base=diff, commit=commit,
          gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
