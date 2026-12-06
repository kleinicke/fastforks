"""sam-3d-body MHR `dense` [V*3, 3000]: is the nonzero pattern (vertex, 24-column block)? usage: dense_blocks.py"""
import gc
import warnings

import torch

import fastforks
from fastforks.pose.models.sam3dbody.mhr import MHR

warnings.filterwarnings("ignore")
m = fastforks.load("sam-3d-body-dinov3-h", mode="portable", device="cpu")
d = max((o.dense for o in gc.get_objects() if isinstance(o, MHR)), key=lambda t: t.shape[0])
for g in (24, 12, 6):
    nz = (d != 0).reshape(-1, 3, d.shape[1] // g, g)  # [V, 3, groups, g]
    per = nz.sum(-1)  # nonzeros per (vertex, coord, group)
    used = per > 0
    vg = used.any(1)  # [V, groups] any coordinate uses the group
    print(f"g={g}: (v,c,group) used {used.sum().item()}, full {(per == g).sum().item()}, partial "
          f"{((per > 0) & (per < g)).sum().item()}; coords agree {(used == vg[:, None]).all().item()}; "
          f"pairs {vg.sum().item()}, max per vertex {vg.sum(1).max().item()}, mean {vg.sum(1).float().mean():.2f}")
print("values inside used groups that are zero:", ((d == 0).reshape(-1, 3, 125, 24) & (d != 0).reshape(-1, 3, 125, 24).any(-1, keepdim=True)).sum().item())
