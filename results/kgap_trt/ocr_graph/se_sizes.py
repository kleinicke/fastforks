"""(C, R) of each fused se_gate step of the v6 kernels programs. usage: se_sizes.py REF..."""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    for k in ("det", "rec"):
        n = getattr(r, k)
        print(ref, k, [tuple(getattr(n, n.bufs[s[1][1]]).shape[1::-1]) for s in n.steps if s[0] == "se_gate"])
