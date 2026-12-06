"""Dump default outputs (no intrinsics) of both pose refs, both modes, two calls each. usage: dump.py OUT.pt"""
import sys, torch, numpy as np
from fastforks import pose
rng = np.random.default_rng(0)
IMAGE = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
BOX = [[60, 20, 230, 235]]
res = {}
for ref in ("sam-3d-body-dinov3-h@1", "gem-x-body@1"):
    for mode in ("portable", "kernels"):
        m = pose.load(ref, mode=mode, device="cuda")
        for i in range(2):
            o = m(IMAGE, boxes=BOX)
            res[ref, mode, i] = {k: v.cpu() for k, v in vars(o).items() if isinstance(v, torch.Tensor)}
        del m; torch.cuda.empty_cache()
torch.save(res, sys.argv[1]); print("saved", len(res))
