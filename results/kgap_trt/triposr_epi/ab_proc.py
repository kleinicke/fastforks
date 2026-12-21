"""triposr kernels: base (`fuse_epilogues` disabled: plain fused GEMMs + torch residual / GELU / GEGLU ops) vs new
(residuals, exact GELU and GEGLU in the GEMM epilogues) in one process, A B A B. Triplane (the TRT row's workload,
512x512 input) and the full call (256^3 mesh). usage: ab_proc.py"""
import json, statistics, time, warnings
import torch
warnings.filterwarnings("ignore")
import fastforks
from fastforks.multiview.models.triposr import model as M

torch.manual_seed(0)
img = torch.rand(1, 3, 512, 512, device="cuda")
models = {}
real = M.fuse_epilogues
for v in ("base", "new"):
    if v == "base":
        M.fuse_epilogues = lambda net: None
    torch.cuda.synchronize(); before = torch.cuda.memory_allocated()
    models[v] = fastforks.load("triposr", mode="kernels", device="cuda")
    torch.cuda.synchronize(); models[v + "_resident_mb"] = (torch.cuda.memory_allocated() - before) >> 20
    M.fuse_epilogues = real


def find_runner(m):
    for name in ("_runner", "runner", "impl", "_impl"):
        r = getattr(m, name, None)
        if r is not None and hasattr(r, "triplane"):
            return r
    return m if hasattr(m, "triplane") else None


def med(f, n=5, reps=7):
    for _ in range(3): f()
    torch.cuda.synchronize(); r = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / n * 1e3)
    return statistics.median(r)


res, planes = {}, {}
with torch.inference_mode():
    for v in ("base", "new", "base", "new"):
        r = find_runner(models[v])
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = torch.cuda.memory_allocated()
        res.setdefault(v + "_triplane_ms", []).append(round(med(lambda: r.triplane(img)), 2))
        res.setdefault(v + "_triplane_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - start) >> 20)
        torch.cuda.reset_peak_memory_stats()
        try:
            res.setdefault(v + "_call_ms", []).append(round(med(lambda: models[v](img), n=2, reps=5), 2))
            res.setdefault(v + "_call_peak_mb", []).append(torch.cuda.max_memory_allocated() >> 20)
        except Exception as e:  # noqa: BLE001
            res["call_error"] = repr(e)[:300]
        planes.setdefault(v, r.triplane(img).float().clone())
d = (planes["new"] - planes["base"]).abs().flatten()
ref = planes["base"].abs().flatten()
diff = {"mean": float(d.mean()), "p99": float(d.quantile(0.99)), "max": float(d.max()), "ref_mean_abs": float(ref.mean())}
res["resident_mb"] = {v: models[v + "_resident_mb"] for v in ("base", "new")}
print("AB", json.dumps({"res": res, "triplane_diff_new_vs_base": diff, "date": time.strftime("%Y-%m-%d"),
                        "gpu": torch.cuda.get_device_name()}, indent=1), flush=True)
