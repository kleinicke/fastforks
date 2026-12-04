"""rtmo kernels: neck/head portable convs with layout variants HEAD_LAYOUT 0 (before), 1 channels-last weights,
2 odd output channels padded to x8, 3 both; all four instances in one process, round robin x2, 1080p.
usage: ab.py REF ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.pose.models.rtmo import model as rm

warnings.filterwarnings("ignore")
H, W = 1080, 1920
VARS = (0, 1, 2, 3)


def med(f, n=40, warm=8):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


def gpu_ms(m, args, kw):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): m(*args, **kw)
        torch.cuda.synchronize()
    return round(sum(e.device_time_total for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA) / 5e3, 3)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
for ref in sys.argv[1:]:
    models, weights = {}, {}
    for v in VARS:
        rm.HEAD_LAYOUT = v
        s = resident()
        models[v] = fastforks.load(ref, mode="kernels", device="cuda")
        weights[v] = (resident() - s) >> 20
    args, kw = bench_inputs(models[0], BenchSize(H, W, 1))
    res = {"resident_mb": weights}
    with torch.inference_mode():
        for v in VARS + VARS:
            m = models[v]
            res.setdefault(f"v{v}_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"v{v}_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        for v in VARS:
            res[f"v{v}_gpu_ms"] = gpu_ms(models[v], args, kw)
        outs = {v: models[v](*args, **kw) for v in VARS}
        diffs = {}
        for v in VARS[1:]:
            fa, fb = ({f.name: getattr(o, f.name) for f in dataclasses.fields(o)} for o in (outs[0], outs[v]))
            ka, kb = fa["keypoints"], fb["keypoints"]
            if ka.shape == kb.shape and ka.numel():
                kd = (ka - kb).abs().flatten().float()
                diffs[v] = dict(n=int(ka.shape[0]), max=float(kd.max()), p99=float(kd.quantile(0.99)), mean=float(kd.mean()))
            else:
                diffs[v] = dict(shape_a=list(ka.shape), shape_b=list(kb.shape))
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, keypoints_vs_v0=diffs,
          commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del models, m, outs; gc.collect(); torch.cuda.empty_cache()
