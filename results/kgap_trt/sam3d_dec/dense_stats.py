"""sam-3d-body MHR pose-corrective `dense` [V*3, 3000]: zero fraction and per-row nonzeros. usage: dense_stats.py"""
import gc
import warnings

import torch

import fastforks
from fastforks.pose.models.sam3dbody.mhr import MHR

warnings.filterwarnings("ignore")
m = fastforks.load("sam-3d-body-dinov3-h", mode="portable", device="cpu")
for o in gc.get_objects():
    if isinstance(o, MHR):
        d = o.dense
        nz = d != 0
        per_row = nz.sum(1).float()
        per_col = nz.sum(0).float()
        print(tuple(d.shape), d.dtype, "nonzero frac", nz.float().mean().item(), "row nnz mean/max",
              per_row.mean().item(), per_row.max().item(), "col nnz mean/max", per_col.mean().item(), per_col.max().item(),
              "sparse", tuple(o.sparse.shape), (o.sparse != 0).float().mean().item())
