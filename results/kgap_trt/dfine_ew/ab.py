"""D-FINE cluster A/B in one process (kernels, CUDA graph): V0 old (cuDNN conv + bias add + SiLU, torch max pool,
addcmul Lab), V1 + dense no-ReLU convs on fvm_conv, V2 + fvm max pool, V3 + Lab scale folded (new default, second
instance), V4 = V3 + TF32 heads (probe only). Speed (median), peak over resident, raw logits / boxes diff vs V0.
usage: ab.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, torch.nn.functional as F, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.detection.models.dfine import model as dm

warnings.filterwarnings("ignore")


def med(f, n=100, reps=7, warm=10):
    for _ in range(warm): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / n * 1e3)
    return round(statistics.median(ts), 3)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    dm.Kernels.fold_lab = False
    mA = fastforks.load(ref, mode="kernels", device="cuda")
    dm.Kernels.fold_lab = True
    mB = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(mA, BenchSize(H, W, 1))
    seen = {}
    for m in (mA, mB):
        r = m._runner; f0 = r._forward
        def rec(x, f0=f0): seen["x"] = x; return f0(x)
        r._forward = rec
    torch_pool = lambda x, k, s, p: F.max_pool2d(x, k, s, p)
    def setv(v):
        m = mA if v < 3 else mB
        cv = m._runner.net.backbone.embedder.stem1.cv
        cv.dense_fvm_no_relu = v >= 1
        if v >= 2: cv.__dict__.pop("max_pool", None)
        else: cv.max_pool = torch_pool
        torch.backends.cuda.matmul.allow_tf32 = v == 4
        mA.release_graphs(); mB.release_graphs()
        return m
    res, outs = {}, {}
    with torch.inference_mode():
        for v in (0, 1, 2, 3, 4, 0, 1, 2, 3, 4):
            m = setv(v)
            res.setdefault(f"V{v}_ms", []).append(med(lambda: m(*args, **kw)))
            gc.collect(); torch.cuda.synchronize(); s = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"V{v}_peak_over_resident_mb", []).append(round((torch.cuda.max_memory_allocated() - s) / 2**20, 1))
            if v not in outs:
                m._runner.release_graphs()
                lg, bx = m._runner._eager(seen["x"]).float().split([m._runner.classes, 4], -1)
                outs[v] = (lg.sigmoid().cpu(), bx.cpu())
    agree = {f"V{v}": dict(score_max=float((outs[v][0] - outs[0][0]).abs().max()), box_max=float((outs[v][1] - outs[0][1]).abs().max()),
                           box_mean=float((outs[v][1] - outs[0][1]).abs().mean())) for v in (1, 2, 3, 4)}
    print("AB", json.dumps(dict(ref=ref, size=hw, res=res, agree=agree, **meta)), flush=True)
    del mA, mB; gc.collect(); torch.cuda.empty_cache()
