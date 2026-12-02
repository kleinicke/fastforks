import json, sys
from collections import defaultdict
d = defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if "ms" in r: d[(r["ref"], r.get("input"))][r["mode"]] = r
for (ref, inp), m in sorted(d.items(), key=lambda x: str(x[0])):
    p, k = m.get("portable"), m.get("kernels")
    if p and k:
        print(f"{ref:28} {str(inp)[:18]:18} portable {p['ms']:8.2f} kernels {k['ms']:8.2f} x{p['ms']/k['ms']:.2f}  mem {p['peak_reserved_mb']:.0f}->{k['peak_reserved_mb']:.0f}")
    else:
        print(ref, inp, list(m))
