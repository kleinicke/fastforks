"""Summary of a fp16_sweep jsonl: non-finite counts and line/text agreement against portable float32. usage: summarize.py JSONL"""
import json
import sys
from collections import defaultdict

rows = [json.loads(x) for x in open(sys.argv[1]) if x.startswith("{")]
base = {(r["ref"], r["input"]): r for r in rows if r["mode"] == "portable" and r["dtype"] == "float32"}
agg = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0.0, 0])  # rows, det nan, det inf, rec nonfinite, line-count diffs,
# positional text diffs, max det, text diffs ignoring the line order
for r in rows:
    a = agg[(r["ref"], r["mode"], r["dtype"])]
    a[0] += 1
    a[1] += sum(d["nan"] for d in r["det"])
    a[2] += sum(d["inf"] for d in r["det"])
    a[3] += r["rec_nonfinite"]
    b = base.get((r["ref"], r["input"]))
    if b is not None and b is not r:
        a[4] += r["lines"] != b["lines"]
        diff = sum(x != y for x, y in zip(r["texts"], b["texts"])) + abs(len(r["texts"]) - len(b["texts"]))
        a[5] += diff
        a[7] += sum(1 for x in set(r["texts"]) ^ set(b["texts"]))
        if diff or r["lines"] != b["lines"]:
            print("DIFF", r["ref"], r["mode"], r["dtype"], r["input"], r["lines"], "vs", b["lines"],
                  [(x, y) for x, y in zip(r["texts"], b["texts"]) if x != y][:3])
    a[6] = max(a[6], max(d["max"] for d in r["det"]))
print("| ref | mode | dtype | inputs | det NaN | det inf | rec non-finite | line-count diffs vs portable fp32 | text diffs (by position) | text diffs (as a set) | det max |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for (ref, mode, dt), a in sorted(agg.items()):
    print(f"| {ref} | {mode} | {dt} | {a[0]} | {a[1]} | {a[2]} | {a[3]} | {a[4]} | {a[5]} | {a[7]} | {a[6]:.4g} |")
