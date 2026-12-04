"""cellpose-sam kernels: the ViT-L block GEMMs (dpt_fused) with fp32 accumulation (current) vs fp16 accumulation
for the K = 1024 GEMMs (proj, fc1) vs all (also fc2, K = 4096). Flows of bench HxW vs a float32 portable reference;
median ms of 7 x 3 `flows` calls, peak allocated above the model / reserved MB. One JSON row per variant.

usage: ab_acc.py HxW
"""
import gc, json, statistics, subprocess, sys, time
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs

h, w = map(int, sys.argv[1].split("x"))
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
ref = "cellpose-sam"
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
img = args[0][None].to('cuda').float() / 255  # bench uint8 [3, H, W] -> [1, 3, H, W] in [0, 1]
r = m._runner
with torch.inference_mode():
    p = fastforks.load(ref, mode="portable", device="cuda", dtype=torch.float32)
    want = p._runner.flows(img).float()
    del p; gc.collect(); torch.cuda.empty_cache()


class Acc:
    def __init__(self, k, kmax): self.k, self.kmax = k, kmax
    def gemm(self, x, wt, *a, acc32=False, **kw):
        return self.k.gemm(x, wt, *a, acc32=acc32 and x.shape[-1] > self.kmax, **kw)


real = r.gemm
for variant, kmax in (("acc32", 0), ("acc16_k1024", 1024), ("acc16_all", 1 << 30)) * 2:
    r.gemm = Acc(real, kmax)
    with torch.inference_mode():
        for _ in range(2): f = r.flows(img)
        torch.cuda.synchronize(); ts = []
        for _ in range(7):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
            for _ in range(3): f = r.flows(img)
            e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / 3)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated()
        f = r.flows(img).float(); torch.cuda.synchronize()
        peak = [round((torch.cuda.max_memory_allocated() - b0) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
    d = (f - want).abs()
    prob = ((f[2] > 0) != (want[2] > 0)).float().mean().item()
    print("AB", json.dumps(dict(ref=ref, input=f"bench {h}x{w}", variant=variant, ms=round(statistics.median(ts), 3),
          peak_mb=peak, flow_mean=round(d[:2].mean().item(), 5), flow_p99=round(d[:2].flatten().quantile(0.99).item() if d[:2].numel() < 2**24 else -1, 5),
          flow_max=round(d[:2].max().item(), 4), logit_mean=round(d[2].mean().item(), 5), cellprob_flip=round(prob, 6),
          commit=commit, gpu=torch.cuda.get_device_name(), torch=torch.__version__, date=time.strftime("%Y-%m-%d"))), flush=True)
