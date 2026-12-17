"""conv_tc routing: base (every conv_tc on gconv2) vs new (`_tc_narrow`: K % 32 == 16 convs with work >= 2^19 on the
CUTLASS conv); both instances in one process, A B A B. hits = conv_tc calls rerouted during the new instance's first
calls (graph capture included). usage: ab.py REF:HxW ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._optimize import ops

warnings.filterwarnings("ignore")
NEW = ops.TC_NARROW_MAX_WORK
hits = [0]
_orig = ops._tc_narrow


def counted(*a):
    r = _orig(*a); hits[0] += int(r); return r


ops._tc_narrow = counted


def med(f, n=30, warm=6):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


def fields(o):
    if dataclasses.is_dataclass(o): return {f.name: getattr(o, f.name) for f in dataclasses.fields(o)}
    if isinstance(o, dict): return o
    return {"out": o}


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    models = {v: fastforks.load(ref, mode="kernels", device="cuda") for v in ("base", "new")}
    args, kw = bench_inputs(models["base"], BenchSize(H, W, 1))
    limit = {"base": 1 << 62, "new": NEW}
    res = {}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new"):
            m = models[v]; ops.TC_NARROW_MAX_WORK = limit[v]
            h0 = hits[0]
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            if v == "new": res.setdefault("hits", []).append(hits[0] - h0)
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {}
        for v in ("base", "new"):
            ops.TC_NARROW_MAX_WORK = limit[v]; outs[v] = fields(models[v](*args, **kw))
        diff = {}
        for k, a in outs["base"].items():
            b = outs["new"][k]
            if torch.is_tensor(a) and a.is_floating_point() and a.shape == b.shape and a.numel():
                diff[k] = float((a.float() - b.float()).abs().max())
            elif torch.is_tensor(a):
                diff[k] = f"shape {list(a.shape)} vs {list(b.shape)}" if a.shape != b.shape else "same-shape non-float"
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, maxdiff_new_vs_base=diff, commit=commit,
          gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del models, m, outs; gc.collect(); torch.cuda.empty_cache()
