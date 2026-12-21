"""memfof kernels: block convs on cuDNN fp32-accumulate conv + `bias_res_relu_` (base) vs pad_conv's fp32-accumulate
fused conv with bias / residual / ReLU in the epilogue (`FUSED_PRECISE`, new); both instances in one process, A B A B.
usage: ab.py [REF ...]"""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.flow.models.memfof import model as mf

warnings.filterwarnings("ignore")
H, W = 1080, 1920


def med(f, n=7, warm=2):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


def flow(o):
    return (o["flow"] if isinstance(o, dict) else getattr(o, "flow", o)).float()


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
for ref in sys.argv[1:] or ["memfof"]:
    models = {}
    for v, flag in (("base", False), ("new", True)):
        mf.FUSED_PRECISE = flag
        models[v] = fastforks.load(ref, mode="kernels", device="cuda")
    n = sum(getattr(c, "_precise", False) for c in models["new"]._runner.net.modules())
    args, kw = bench_inputs(models["base"], BenchSize(H, W, 1))
    res = {}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new"):
            m = models[v]
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        a, b = (flow(models[v](*args, **kw)) for v in ("base", "new"))
        d = (a - b).abs()
        diff = dict(max=float(d.max()), mean=float(d.mean()), p99=float(d.flatten()[::97].quantile(0.99)))
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", precise_convs=n, res=res, flow_new_vs_base_px=diff, commit=commit,
          gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del models, m; gc.collect(); torch.cuda.empty_cache()
