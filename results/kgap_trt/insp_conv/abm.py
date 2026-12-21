"""O49 A/B of the shipped switch `Kernels.paa_nhwc` (env PAA=0/1), one setting per process: wall ms (median of
7 x 50 calls), peak allocated MiB over the timed calls, AIM-500 MAD vs GT (20 images) and max/mean diff vs PAA=0.
usage: PAA=0|1 abm.py REF"""
import os, statistics, sys, warnings
import torch, fastforks
from torchvision.io import read_image, ImageReadMode
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.matting.models.inspyrenet import model as im
warnings.filterwarnings("ignore")
ref, paa = sys.argv[1], os.environ["PAA"] == "1"
im.Kernels.paa_nhwc = paa
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated() / 2**20
    ts = []
    for _ in range(7):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(50):
            m(*args, **kw)
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 50)
    peak = torch.cuda.max_memory_allocated() / 2**20
    del args, kw
    D = "/home/florian/projects/data/matting/AIM-500"
    names = sorted(os.listdir(f"{D}/im"))[::25]
    mads, alphas = [], []
    for n in names:
        img = read_image(f"{D}/im/{n}", ImageReadMode.RGB).cuda()[None].float() / 255
        gt = read_image(f"{D}/alpha/{n[:-4]}.png", ImageReadMode.GRAY).cuda()[0].float() / 255
        a = m._runner(img, None)["alpha"][0].float()
        mads.append(float((a - gt).abs().mean()))
        alphas.append(a.half().cpu())
out = f"{os.environ['TMPDIR']}/alpha_{ref}_{int(paa)}.pt"
torch.save(alphas, out)
line = f"{ref} paa_nhwc={int(paa)}: {statistics.median(ts):.3f} ms  peak {peak:.0f} MiB (resident {resident:.0f})  MAD-GT {statistics.mean(mads)*1e3:.3f}e-3"
base = f"{os.environ['TMPDIR']}/alpha_{ref}_0.pt"
if paa and os.path.exists(base):
    b = torch.load(base)
    line += f"  vs paa_nhwc=0 max {max(float((x.float()-y.float()).abs().max()) for x, y in zip(alphas, b)):.4f}"
    line += f" mean {statistics.mean(float((x.float()-y.float()).abs().mean()) for x, y in zip(alphas, b))*1e3:.4f}e-3"
print(line, flush=True)
