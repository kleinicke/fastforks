"""Match sets of two saved sparse-matcher outputs (`loftr/ab.py`): counts, the share of A's matches that B has within
TOL px on both sides (nearest B match by image-1 point), and the score difference of those. usage: cmp.py A B [TOL]"""
import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
k1a, k2a, k1b, k2b = (t.float() for t in (a["keypoints1"], a["keypoints2"], b["keypoints1"], b["keypoints2"]))
d, j = torch.cdist(k1a, k1b).min(1)
ok = (d <= tol) & ((k2a - k2b[j]).norm(dim=1) <= tol)
ds = (a["scores"].float()[ok] - b["scores"].float()[j[ok]]).abs()
print(f"{sys.argv[1]} vs {sys.argv[2]}: matches {len(k1a)} vs {len(k1b)}, A in B within {tol} px {ok.float().mean().item():.4f}, "
      f"kp2 error of those mean {(k2a[ok] - k2b[j[ok]]).norm(dim=1).mean().item():.4f} px, score diff max {ds.max().item():.3e}")
