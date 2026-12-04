"""A/B of the raft_flow window lookup: warp-per-pixel `corr_lookup_*` (old) vs tensor-core `corr_tile_*` (new).

usage: ab_tile.py REF H W   (kernels mode; inputs: the bench pair and DAVIS bmx-trees 00010/00011 resized to H x W)
Prints one JSON row per (input, variant): median ms of 7 calls, peak allocated / reserved MB, main output vs old.
"""
import gc, json, statistics, subprocess, sys, time
import numpy as np, torch, torch.nn.functional as F, fastforks
from PIL import Image
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import raft_flow

ref, H, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
tile_launch = raft_flow.corr_lookup


def warp_launch(k, kernel, *a):
    return tile_launch(k, kernel.replace("corr_tile", "corr_lookup"), *a)


def main_out(o):
    for name in ("flow", "image", "frame", "frames"):
        if hasattr(o, name):
            return getattr(o, name)
    return o[0] if isinstance(o, (tuple, list)) else o


def davis(i):
    x = np.asarray(Image.open(f"/home/florian/projects/data/davis2017/DAVIS/JPEGImages/480p/bmx-trees/{i:05d}.jpg"))
    return F.interpolate(torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255, (H, W), mode="bilinear", antialias=True).clamp(0, 1)


def med(f, n=7, warm=2):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


args, kw = None, None
real = [davis(10), davis(11)]
for variant, launch in (("warp", warp_launch), ("tile", tile_launch), ("warp", warp_launch), ("tile", tile_launch)):
    raft_flow.corr_lookup = launch
    m = fastforks.load(ref, mode="kernels", device="cuda")  # fresh: graphs capture the patched launches
    args, kw = bench_inputs(m, BenchSize(H, W, 8))
    j = 0
    rargs = list(args)
    for i, a in enumerate(rargs):
        if torch.is_tensor(a) and a.dim() == 4 and j < 2:
            rargs[i] = real[j].to(a.device, a.dtype); j += 1
    for inp, (aa, kk) in (("bench", (args, kw)), ("davis-bmx", (tuple(rargs), kw))):
        with torch.inference_mode():
            out = main_out(m(*aa, **kk)).float()
            ms = med(lambda: m(*aa, **kk))
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated()
            m(*aa, **kk); torch.cuda.synchronize()
            peak = [round((torch.cuda.max_memory_allocated() - b0) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
        key = (inp,)
        globals().setdefault("REF", {})
        base = REF.setdefault(key, out)
        d = (out - base).abs()
        print("AB", json.dumps(dict(ref=ref, input=f"{inp} {H}x{W}", variant=variant, ms=ms, peak_mb=peak, mean_vs_warp=float(d.mean()), max_vs_warp=float(d.max()), commit=commit, gpu=torch.cuda.get_device_name(), torch=torch.__version__, date=time.strftime("%Y-%m-%d"))), flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
