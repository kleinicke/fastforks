"""Count fused steps (se_scale with residual, add_up, cat_nhwc) and plain adds of each v6 kernels program.
usage: step_count.py REF..."""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    for k in ("det", "rec"):
        s = getattr(r, k).steps
        print(ref, k, "se_scale+r", sum(t[0] == "se_scale" and len(t[1]) == 3 for t in s),
              "add_up", sum(t[0] == "add_up" for t in s), "cat_nhwc", sum(t[0] == "cat_nhwc" for t in s),
              "add", sum(t[0] == "add" for t in s), "nearest", sum(t[0] == "nearest_interp" for t in s))
