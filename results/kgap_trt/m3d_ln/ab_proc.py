"""metric3d-vit-large kernels: base (upstream LayerNorm2d: fp32 under autocast, NCHW copies) vs new (`_layer_norm_nhwc`),
one process, A B A B. usage: ab_proc.py H W"""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import override
from fastforks.depth.models.metric3d import model as mm


def upstream_ln(self, x):
    return mm.LayerNorm2d.forward(self, x)


warnings.filterwarnings("ignore")
H, W = int(sys.argv[1]), int(sys.argv[2])
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
torch.cuda.synchronize(); b0 = torch.cuda.memory_allocated()
m = fastforks.load("metric3d-vit-large", mode="kernels", device="cuda")
torch.cuda.synchronize(); resident = (torch.cuda.memory_allocated() - b0) >> 20
args, kw = bench_inputs(m, BenchSize(H, W, 1))


def med(f, n=9, warm=3):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


res, outs = {}, {}
with torch.inference_mode():
    for v in ("base", "new", "base", "new"):
        for mod in m._runner.net.decoder.modules():
            if isinstance(mod, mm.LayerNorm2d):
                override(mod, mm._layer_norm_nhwc if v == "new" else upstream_ln)
        res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); s = torch.cuda.memory_allocated()
        o = m(*args, **kw); torch.cuda.synchronize()
        res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs.setdefault(v, {"depth": o.depth.float().clone(), "normals": o.normals.float().clone()})
d0, d1 = outs["base"]["depth"], outs["new"]["depth"]
rel = (d1 - d0).abs() / d0.abs().clamp_min(1e-3)
ang = torch.rad2deg(torch.acos((outs["base"]["normals"] * outs["new"]["normals"]).sum(-1).clamp(-1, 1)))
print("AB", json.dumps(dict(ref="metric3d-vit-large", input=f"{H}x{W}", res=res, resident_mb=resident,
      depth_rel_new_vs_base=dict(mean=float(rel.mean()), p99=float(rel.flatten().quantile(0.99)), max=float(rel.max())),
      normal_deg_new_vs_base=dict(mean=float(ang.mean()), p99=float(ang.flatten().quantile(0.99))),
      commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d")), indent=1), flush=True)
