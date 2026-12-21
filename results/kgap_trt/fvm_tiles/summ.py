"""Summarise ab.log: GPU kernel time per call (min of the two passes) base -> new, wall of pass 2, peaks, output equality."""
import collections, json, sys
R = collections.defaultdict(lambda: collections.defaultdict(list)); EQ = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else "ab.log"):
    if l.startswith("AB "):
        d = json.loads(l[3:]); R[(d["ref"], d["input"])][d["var"]].append(d)
    elif l.startswith("OUT_EQUAL "):
        d = json.loads(l[10:]); EQ[(d["ref"], d["input"])] = d["equal"]
print("| ref | input | GPU ms base | GPU ms new | change | eager ms base / new (pass 2) | peak alloc / reserved MB | outputs |")
print("|---|---|---|---|---|---|---|---|")
for k, v in R.items():
    b, n = min(x["gpu_ms"] for x in v["base"]), min(x["gpu_ms"] for x in v["new"])
    print(f"| {k[0]} | {k[1]} | {b:.3f} | {n:.3f} | {100 * (n / b - 1):+.1f} % | {v['base'][1]['ms']:.2f} / {v['new'][1]['ms']:.2f} | "
          f"{v['base'][0]['peak_alloc_mb']} / {v['base'][0]['peak_reserved_mb']} -> {v['new'][0]['peak_alloc_mb']} / {v['new'][0]['peak_reserved_mb']} | {'equal' if EQ.get(k) else 'DIFF'} |")
