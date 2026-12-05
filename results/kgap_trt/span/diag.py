"""Where before/after differ most vs the portable float32 reference. usage: diag.py REF H W BEFORE.pt AFTER.pt"""
import sys

import torch

import fastforks
from fastforks._core.bench import synthetic_image

ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
b, a = torch.load(sys.argv[4]).float(), torch.load(sys.argv[5]).float()
img = synthetic_image(h, w, torch.device("cuda"))
with torch.inference_mode():
    r = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")(img).image.float().cpu()
d = (a - b).abs()
i = int(d.flatten().argmax())
idx = torch.unravel_index(torch.tensor(i), d.shape)
print("argmax", [int(t) for t in idx], "before", float(b.flatten()[i]), "after", float(a.flatten()[i]), "fp32", float(r.flatten()[i]))
print("count |diff|>0.1:", int((d > 0.1).sum()))
for name, t in (("before", b), ("after", a)):
    e = (t - r).abs()
    print(name, "vs fp32: max", float(e.max()), "mean", float(e.mean()), "p99", float(e.flatten().kthvalue(int(0.99 * e.numel())).values))
for name, t in (("before", b), ("after", a)):
    e = (t - r).abs()
    print(name, "nan", int(t.isnan().sum()), "|err|>0.1", int((e > 0.1).sum()), "rows", sorted({int(x) for x in (e > 0.1).nonzero()[:, 2].tolist()})[:20])
