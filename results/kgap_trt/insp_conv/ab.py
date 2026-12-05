"""A/B of nhwc.py variants: wall ms (CUDA graph, median of 7 x 50) and alpha vs variant 0 / AIM-500 GT on 20 images.
usage: ab.py REF VARIANT [VARIANT ...]"""
import os, sys, statistics, warnings
import torch, fastforks
from torchvision.io import read_image, ImageReadMode
from fastforks._core.bench import BenchSize, bench_inputs
sys.path.insert(0, os.path.dirname(__file__))
import nhwc
warnings.filterwarnings("ignore")
ref, variants = sys.argv[1], [int(v) for v in sys.argv[2:]]
D = "/home/florian/projects/data/matting/AIM-500"
names = sorted(os.listdir(f"{D}/im"))[::25]
imgs = [read_image(f"{D}/im/{n}", ImageReadMode.RGB).cuda()[None].float() / 255 for n in names]
gts = [read_image(f"{D}/alpha/{n[:-4]}.png", ImageReadMode.GRAY).cuda()[0].float() / 255 for n in names]
base = None
for v in variants:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    nhwc.install(m._runner, v)
    args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
    with torch.inference_mode():
        for _ in range(5): m(*args, **kw)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(7):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(50): m(*args, **kw)
            e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 50)
        peak = torch.cuda.max_memory_allocated() / 2**20
        alphas = [m._runner(im, None)["alpha"][0].float() for im in imgs]
    mad = statistics.mean(float((a - g).abs().mean()) for a, g in zip(alphas, gts))
    if base is None:
        base = alphas
    dmax = max(float((a - b).abs().max()) for a, b in zip(alphas, base))
    dmean = statistics.mean(float((a - b).abs().mean()) for a, b in zip(alphas, base))
    print(f"{ref} v{v}: {statistics.median(ts):.3f} ms  peak {peak:.0f} MiB  MAD-GT {mad*1e3:.3f}e-3  "
          f"vs v{variants[0]} max {dmax:.4f} mean {dmean*1e3:.4f}e-3", flush=True)
    del m; torch.cuda.empty_cache()
