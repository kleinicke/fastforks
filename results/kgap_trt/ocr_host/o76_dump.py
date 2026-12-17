"""Dump detector maps + components (kernels fp16) for host DB benchmarks."""
import pickle
import sys
import warnings

import torch

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
out = []
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    for h, w in ((1080, 1920), (720, 1280), (1920, 1080), (1500, 1100)):
        img = torch.from_numpy(text_page(h, w)).permute(2, 0, 1).cuda()[None].contiguous()
        with torch.inference_mode():
            bgr = r._levels(img)
            pred = r._detect(r._det_input(bgr))
            comps = R.components(pred > R.DET_THRESH, r._labels)
            out.append((ref, (h, w), tuple(bgr.shape[-2:]), pred.float().cpu().numpy(), comps, r.ctx.params.box_threshold,
                        r.ctx.params.unclip_ratio, r.max_candidates))
    del r
    torch.cuda.empty_cache()
pickle.dump(out, open("/home/florian/.cache/ff_r5_tmp/o76/data.pkl", "wb"))
print(len(out), [len(o[4]) for o in out])
