"""DSB2018 AP (tools/eval_cellpose.py metric, every 5th of the 134 stage1_test images: 27) of cellpose-sam kernels mode with the ViT
block GEMMs accumulating in fp32 (current), fp16 for K = 1024 (proj, fc1) or fp16 everywhere (also fc2).

usage: eval_acc.py VARIANT   (acc32 | acc16_k1024 | acc16_all); prints one JSON row.
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import eval_cellpose as ev
import fastforks.detection as det

variant = sys.argv[1]
kmax = {"acc32": 0, "acc16_k1024": 1024, "acc16_all": 1 << 30}[variant]
m = det.load("cellpose-sam", mode="kernels", device="cuda")
r = m._runner
real = r.gemm


class Acc:
    def gemm(self, x, w, *a, acc32=False, **kw):
        return real.gemm(x, w, *a, acc32=acc32 and x.shape[-1] > kmax, **kw)


r.gemm = Acc()


def call(img):
    masks = m(img).masks
    lab = torch.zeros(masks.shape[1:], dtype=torch.int32, device=masks.device)
    for k in range(masks.shape[0] - 1, -1, -1):
        lab[masks[k].bool()] = k + 1
    return lab.cpu().numpy()


gts, paths = ev.truth(5), ev.files(5)
imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
for im in imgs[:3]: call(im)
scores, times = [], []
for p, im in zip(paths, imgs):
    torch.cuda.synchronize(); t = time.perf_counter(); lab = call(im); torch.cuda.synchronize()
    times.append(time.perf_counter() - t); scores.append(ev.average_precision(gts[p.name], lab))
s = np.mean(scores, 0)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
print("EVAL", json.dumps(dict(ref="cellpose-sam", mode="kernels", variant=variant, dataset="dsb2018-every5", n=len(paths),
      ap50=round(float(s[0]) * 100, 2), ap75=round(float(s[5]) * 100, 2), ap90=round(float(s[8]) * 100, 2),
      dsb=round(float(s.mean()) * 100, 2), ms_per_img=round(float(np.median(times)) * 1e3, 2), commit=commit,
      gpu=torch.cuda.get_device_name(), torch=torch.__version__, date=time.strftime("%Y-%m-%d"))), flush=True)
