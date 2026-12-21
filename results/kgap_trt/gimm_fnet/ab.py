"""gimm-vfi kernels: RAFT's fnet / cnet as modules on `cudnn_hacc` (base, `ENGINE_ENCODERS` off) and on the RAFT
kernels engine (engine), same model instance.
usage: ab.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.interpolation.models.gimm_vfi import model as gm

warnings.filterwarnings("ignore")


def med(f, n=7, warm=2):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 2)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
VARIANTS = ("base", "engine")
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    net = m._runner.net
    def setv(v):
        gm.ENGINE_ENCODERS = v == "engine"
        if m._runner.graphs is not None: m._runner.graphs.release()

    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    with torch.inference_mode():
        res = {}
        for v in VARIANTS + VARIANTS:
            setv(v)
            res.setdefault(f"{v}_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"{v}_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {}
        for v in VARIANTS:
            setv(v)
            o = m(*args, **kw)
            outs[v] = next(iter(o.values())).float() if isinstance(o, dict) else o.frame.float()
        diffs = {v: [float((outs[v] - outs["base"]).abs().max()), float((outs[v] - outs["base"]).abs().mean())] for v in VARIANTS[1:]}
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, maxdiff_meandiff=diffs, **meta)), flush=True)
    del m, outs; gc.collect(); torch.cuda.empty_cache()
