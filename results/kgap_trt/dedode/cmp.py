"""Two saved DeDoDe outputs (`loftr/ab.py`): keypoint recall (A's keypoints with a B keypoint within TOL px), then the
match sets as loftr/cmp.py (matched pairs as coordinates). usage: cmp.py A B [TOL]"""
import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
rec = [(torch.cdist(a[k].float(), b[k].float()).min(1)[0] <= tol).float().mean().item() for k in ("keypoints1", "keypoints2")]
m = [(d["keypoints1"][d["pairs"][:, 0]].float(), d["keypoints2"][d["pairs"][:, 1]].float(), d["scores"].float()) for d in (a, b)]
(k1a, k2a, sa), (k1b, k2b, sb) = m
d, j = torch.cdist(k1a, k1b).min(1)
ok = (d <= tol) & ((k2a - k2b[j]).norm(dim=1) <= tol)
print(f"{sys.argv[1]} vs {sys.argv[2]}: keypoint recall {rec[0]:.4f} / {rec[1]:.4f}, matches {len(k1a)} vs {len(k1b)}, "
      f"A in B within {tol} px {ok.float().mean().item():.4f}, score diff max {(sa[ok] - sb[j[ok]]).abs().max().item():.3e}")
