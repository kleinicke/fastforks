"""Count the fused se_gate steps of each v6 kernels program. usage: se_count.py REF..."""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    nets = {k: getattr(r, k, None) for k in ("det", "rec")}
    nets = nets if any(nets.values()) else {k: getattr(getattr(r, "net", r), k, None) for k in ("det", "rec")}
    print(ref, {k: sum(s[0] == "se_gate" for s in n.steps) if n is not None else None for k, n in nets.items()},
          {k: sum(s[0] == "hardsigmoid" for s in n.steps) if n is not None else None for k, n in nets.items()})
