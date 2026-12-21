"""Count the steps of one op in each v6 kernels program. usage: op_count.py OP REF..."""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
for ref in sys.argv[2:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    for k in ("det", "rec"):
        print(ref, k, sys.argv[1], sum(t[0] == sys.argv[1] for t in getattr(r, k).steps))
