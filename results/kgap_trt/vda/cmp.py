"""cmp.py A.pt B.pt: mean / p99 |A - B| relative to median |A|, max abs, torch.equal."""
import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
d = (a - b).abs().flatten()
med = a.abs().median()
q = d[torch.randperm(d.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]]
print(f"{sys.argv[2]} vs {sys.argv[1]}: rel mean {float(d.mean() / med):.5f} p99 {float(q.quantile(0.99) / med):.5f} "
      f"max {float(d.max()):.4g} equal {torch.equal(a, b)}")
