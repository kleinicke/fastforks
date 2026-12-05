"""max / mean / p99 |a - b| of two saved edges maps. usage: cmp.py A B"""
import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
d = (a.float() - b.float()).abs().flatten()
print(f"{sys.argv[1]} vs {sys.argv[2]}: max {d.max().item():.3e} mean {d.mean().item():.3e} "
      f"p99 {d.kthvalue(max(1, int(0.99 * d.numel()))).values.item():.3e}")
