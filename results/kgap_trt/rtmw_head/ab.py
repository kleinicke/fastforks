"""rtmpose family kernels: head convs as before (base) vs output channels padded to x8 + channels-last weights
(`PAD_HEAD`, new); both instances in one process, A B A B, 1080p. usage: ab.py FUSED_PRECISE(0|1) REF ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.pose.models.rtmpose import model as rm

warnings.filterwarnings("ignore")
H, W = 1080, 1920
rm.FUSED_PRECISE = sys.argv[1] == "1"


def med(f, n=30, warm=6):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
for ref in sys.argv[2:]:
    models, weights = {}, {}
    for v, flag in (("base", False), ("new", True)):
        rm.PAD_HEAD = flag
        s = resident()
        models[v] = fastforks.load(ref, mode="kernels", device="cuda")
        weights[v] = (resident() - s) >> 20
    args, kw = bench_inputs(models["base"], BenchSize(H, W, 1))
    res = {"resident_mb": weights}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new"):
            m = models[v]
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        oa, ob = (models[v](*args, **kw) for v in ("base", "new"))
        fa, fb = ({f.name: getattr(o, f.name) for f in dataclasses.fields(o)} for o in (oa, ob))
        ka, kb = fa["keypoints"], fb["keypoints"]
        kd = (ka - kb).abs().flatten() if ka.shape == kb.shape and ka.numel() else None
        kstat = None if kd is None else dict(max=float(kd.max()), p99=float(kd.float().quantile(0.99)), mean=float(kd.float().mean()))
    print("AB", json.dumps(dict(ref=ref, fused_precise=rm.FUSED_PRECISE, input=f"{H}x{W}", res=res,
          keypoints_new_vs_base=kstat, commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del models, m; gc.collect(); torch.cuda.empty_cache()
