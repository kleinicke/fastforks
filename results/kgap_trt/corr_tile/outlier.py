"""Is the tile-vs-warp max diff on DAVIS a lookup error or iteration chaos? Both kernels variants vs portable.

usage: outlier.py REF H W   (DAVIS bmx-trees 00010/00011 resized; one JSON row per variant: main output vs portable
fp32, mean / p99.9 / max abs diff and share of pixels over 1 px, and tile vs warp)
"""
import gc, json, subprocess, sys, time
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


outs = {}
for variant, mode, launch in (("portable", "portable", tile_launch), ("warp", "kernels", warp_launch), ("tile", "kernels", tile_launch)):
    raft_flow.corr_lookup = launch
    m = fastforks.load(ref, mode=mode, device="cuda")
    args, kw = bench_inputs(m, BenchSize(H, W, 8))
    j, rargs = 0, list(args)
    for i, a in enumerate(rargs):
        if torch.is_tensor(a) and a.dim() == 4 and j < 2:
            rargs[i] = davis(10 + j).to(a.device, a.dtype); j += 1
    with torch.inference_mode():
        outs[variant] = main_out(m(*rargs, **kw)).float()
    del m; gc.collect(); torch.cuda.empty_cache()


def stats(a, b):
    d = (a - b).abs()
    if d.dim() == 4 and d.shape[1] == 2:
        d = d.norm(dim=1)
    q = torch.quantile(d.flatten()[:: max(1, d.numel() // 2**24)], 0.999)
    return dict(mean=float(d.mean()), p999=float(q), max=float(d.max()), share_gt_1px=float((d > 1).float().mean()))


for v in ("warp", "tile"):
    print("OUT", json.dumps(dict(ref=ref, input=f"davis-bmx {H}x{W}", variant=v, vs_portable=stats(outs[v], outs["portable"]),
        commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
print("OUT", json.dumps(dict(ref=ref, input=f"davis-bmx {H}x{W}", variant="tile_vs_warp", stats=stats(outs["tile"], outs["warp"]))), flush=True)
