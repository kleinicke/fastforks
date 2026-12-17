"""gmflow kernels: chunked score GEMMs + expectation2 (base) vs one gmflow_match pass (FUSED_MATCH, new), same model
instance, A B A B; plus the attention alone at the 1080p token count. usage: ab.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.flow.models.gmflow import model as gm

warnings.filterwarnings("ignore")


def med(f, n=20, warm=4):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
with torch.inference_mode():
    n = 136 * 240
    q = torch.randn(1, 128, n, device="cuda").transpose(1, 2)  # the matching's own [B, C, H*W] layout
    k = torch.randn(1, 128, n, device="cuda").transpose(1, 2)
    v = torch.rand(1, n, 2, device="cuda") * 240
    res = {}
    for flag in (False, True, False, True):
        gm.FUSED_MATCH = flag
        res.setdefault(str(flag), []).append(med(lambda: gm._chunked(q, k, v, fused_expectation=True)))
    gm.FUSED_MATCH = False; a = gm._chunked(q, k, v, fused_expectation=True)
    gm.FUSED_MATCH = True; b = gm._chunked(q, k, v, fused_expectation=True)
    print("ATTN", json.dumps(dict(tokens=n, ms=res, maxdiff=float((a - b).abs().max()), **meta)), flush=True)
    del q, k, v, a, b
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    res = {}
    with torch.inference_mode():
        for flag in (False, True, False, True):
            gm.FUSED_MATCH = flag
            res.setdefault(f"{flag}_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"{flag}_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {}
        for flag in (False, True):
            gm.FUSED_MATCH = flag
            o = m(*args, **kw)
            outs[flag] = (o.flow if hasattr(o, "flow") else o["flow"]).float()
        d = (outs[False] - outs[True]).abs()
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, maxdiff=float(d.max()), meandiff=float(d.mean()), **meta)), flush=True)
    del m, outs; gc.collect(); torch.cuda.empty_cache()
