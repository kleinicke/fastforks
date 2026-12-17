"""A/B of the IGEV-style final upsampling in kernels mode: `stereo_ops.convex_upsample` (one kernel: softmax over
the 9 logits + convex upsampling of disp * 4) vs the previous torch softmax + `context_upsample` (fp32).

usage: ab_spx.py REF H W   (bench inputs; one JSON row per variant: median ms of 7 x 5 calls, peak allocated above
the model / reserved MB, max / mean |diff| vs variant `base` in px)
"""
import gc, json, statistics, subprocess, sys, time
import torch, torch.nn.functional as F, fastforks
from fastforks.kernels import stereo_ops
from fastforks.shared.igev_blocks.net.submodule import context_upsample
from fastforks._core.bench import BenchSize, bench_inputs

ref, H, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
new = stereo_ops.convex_upsample


def old(disp, logits, scale=4.0):
    return context_upsample(disp.float() * scale, F.softmax(logits.float(), 1)).unsqueeze(1)


m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(H, W, 1))
ref_out = None
for variant in ("base", "spx", "base", "spx"):
    stereo_ops.convex_upsample = old if variant == "base" else new
    with torch.inference_mode():
        for _ in range(3): o = m(*args, **kw)
        torch.cuda.synchronize(); ts = []
        for _ in range(7):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
            for _ in range(5): o = m(*args, **kw)
            e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / 5)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated()
        o = m(*args, **kw); torch.cuda.synchronize()
        peak = [round((torch.cuda.max_memory_allocated() - b0) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
    t = (o if torch.is_tensor(o) else o.disparity).float()
    if ref_out is None: ref_out = t.clone()
    d = (t - ref_out).abs()
    print("AB", json.dumps(dict(ref=ref, input=f"bench {H}x{W}", variant=variant, ms=round(statistics.median(ts), 3), peak_mb=peak, max_diff_px=float(d.max()), mean_diff_px=float(d.mean()), commit=commit, gpu=torch.cuda.get_device_name(), torch=torch.__version__, date=time.strftime("%Y-%m-%d"))), flush=True)
