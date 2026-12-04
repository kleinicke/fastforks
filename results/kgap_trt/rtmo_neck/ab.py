"""RTMO kernels: portable fp16 neck convs + head (base) vs the neck convs and/or head through `fastforks._optimize`
(neck; q97: the neck on the fp32-accumulating precise convs), instances in one process, A B A B. usage: ab.py REF ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.pose.models.rtmo import model as rtmo

warnings.filterwarnings("ignore")
H, W = 1080, 1920
VARIANTS = {"base": (False, False), "new": (True, False)}  # neck: fp32-accumulate fused convs (shared.precise_conv)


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
for ref in sys.argv[1:]:
    models, weights = {}, {}
    for v, (nk, hk) in VARIANTS.items():
        rtmo.NECK_KERNELS, rtmo.HEAD_KERNELS = nk, hk
        s = resident()
        models[v] = fastforks.load(ref, mode="kernels", device="cuda")
        weights[v] = (resident() - s) >> 20
    args, kw = bench_inputs(models["base"], BenchSize(H, W, 1))
    res = {}
    with torch.inference_mode():
        for v in (*VARIANTS, *VARIANTS):
            m = models[v]
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        size = models["base"]._runner.ctx.params.size
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randint(0, 256, (1, 3, size, size), device="cuda", generator=g).float()
        a = models["base"]._runner._dense(x)
        diff = {}
        for v in VARIANTS:
            b = models[v]._runner._dense(x)
            diff[v] = [dict(shape=list(p.shape), max_abs=float((p - q).abs().max()), ref_absmax=float(p.abs().max())) for p, q in zip(a, b)]
        oa, ob = (models[v](*args, **kw) for v in ("base", "new"))
        fa, fb = ({f.name: getattr(o, f.name) for f in dataclasses.fields(o)} for o in (oa, ob))
        people = {k: [tuple(fa[k].shape), tuple(fb[k].shape)] for k in fa if isinstance(fa[k], torch.Tensor)}
        ka, kb = fa["keypoints"], fb["keypoints"]
        kd = float((ka - kb).abs().max()) if ka.shape == kb.shape and ka.numel() else None
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, weights_mb=weights, dense_new_vs_base=diff, people=people,
          keypoints_max_abs=kd, commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del models, m; gc.collect(); torch.cuda.empty_cache()
