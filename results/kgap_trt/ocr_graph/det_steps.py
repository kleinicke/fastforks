"""Step names, attrs and output shapes of a v6 kernels detector program (1080x1920 text_page). usage: det_steps.py REF [det|rec]"""
import sys
import warnings

import torch

import fastforks
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
r = fastforks.load(sys.argv[1], mode="kernels", device="cuda")._runner
net = getattr(r, sys.argv[2] if len(sys.argv) > 2 else "det")
shapes = {}
orig = {}
import fastforks.ocr.models.ppocrv6.net as N  # noqa: E402

for name, f in list(N._OPS.items()):
    def wrap(*a, _f=f, _n=name, **k):
        out = _f(*a, **k)
        o = out[0] if isinstance(out, (tuple, list)) else out
        shapes.setdefault(_n, []).append((tuple(o.shape), o.is_contiguous(memory_format=torch.channels_last) if o.dim() == 4 else None,
                                          [tuple(x.shape) for x in a if torch.is_tensor(x)][:4], {kk: v for kk, v in k.items() if not torch.is_tensor(v)}))
        return out
    N._OPS[name] = wrap
with torch.inference_mode():
    page = r._det_input(r._levels(img))
    r.det(page) if net is r.det else None
for n, v in shapes.items():
    print(n, len(v))
    for s in v if n in {"concat", "cat", "upsample", "multiply", "resize", "interpolate", "add", "nearest_interp"} else v[:2]:
        print("   ", s)
