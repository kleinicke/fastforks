"""nnfoundation-vit feature parity on the 8 TotalSegmentator cases (centre 192^3 crop, as the docs' featparity rows):
`ref DIR` saves the portable float32 features (within 2.3e-5 rel. L2 of the upstream fp32 encoder, docs row portable32);
`cmp DIR MODE` prints cos / rel. L2 of MODE (float16) against them. usage: featparity.py ref|cmp DIR [MODE]"""
import json
import sys
import warnings

import nibabel as nib
import numpy as np
import torch

from fastforks import volume

warnings.filterwarnings("ignore")
CASES = ["s0013", "s0291", "s0440", "s0687", "s0923", "s0933", "s1119", "s1212"]
ROOT = "/home/florian/projects/data/totalsegmentator_subset"
what, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "portable"


def crop(case):
    image = nib.as_closest_canonical(nib.load(f"{ROOT}/{case}/ct.nii.gz"))
    v = np.asarray(image.dataobj, dtype=np.float32).transpose(2, 1, 0)
    starts = [max(0, (n - 192) // 2) for n in v.shape]
    return np.ascontiguousarray(v[tuple(slice(s, s + 192) for s in starts)])


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
kw = {"dtype": "float32"} if what == "ref" else {}
model = volume.load("nnfoundation-vit", mode="portable" if what == "ref" else mode, device="cuda", **kw)
cos, rel = [], []
with torch.inference_mode():
    for case in CASES:
        f = model(crop(case)).features[0].float()
        if what == "ref":
            torch.save(f.cpu(), f"{out}/{case}.pt")
            continue
        a, b = f.double().reshape(-1), torch.load(f"{out}/{case}.pt").cuda().double().reshape(-1)
        cos.append(float(a @ b / (a.norm() * b.norm())))
        rel.append(float((a - b).norm() / b.norm()))
if what == "cmp":
    print(json.dumps({"ref": "nnfoundation-vit", "mode": mode, "dataset": "totalseg-featparity-portable32-8", "n": len(cos),
                      "cos_min": min(cos), "cos_mean": sum(cos) / len(cos), "rel_l2": sum(rel) / len(rel),
                      "rel_l2_max": max(rel), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}))
