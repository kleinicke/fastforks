"""Median load / first call / steady / peaks per ref of probe rows; usage: table.py A.jsonl[:filter] B.jsonl[:filter] ..."""
import collections, json, statistics as st, sys
cols = []
for arg in sys.argv[1:]:
    path, _, flt = arg.partition(":")
    rows = [json.loads(l) for l in open(path)]
    if flt:
        rows = [r for r in rows if str(r.get("noprime")) == flt]
    d = collections.defaultdict(list)
    for r in rows:
        d[r["ref"]].append(r)
    cols.append((arg, d))
refs = list(dict.fromkeys(r for _, d in cols for r in d))
print("ref | " + " | ".join(f"{a}: load first sum steady pkA/pkR (newsize first)" for a, _ in cols))
for ref in refs:
    out = [ref]
    for _, d in cols:
        rr = d[ref]
        if not rr:
            out.append("-"); continue
        L = st.median(r["load_s"] for r in rr); F = st.median(r["sizes"][0]["first_ms"] for r in rr)
        S = st.median(r["sizes"][0]["ms"] for r in rr); N = st.median(r["sizes"][1]["first_ms"] for r in rr)
        p = rr[0]["sizes"][0]
        out.append(f"{L:.2f} {F:.0f} {L*1e3+F:.0f} {S:.2f} {max(q['sizes'][0]['peak_alloc_mb'] for q in rr)}/{max(q['sizes'][0]['peak_reserved_mb'] for q in rr)} ({N:.0f})")
    print(" | ".join(out))
