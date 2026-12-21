"""Rows of a speed_check jsonl vs the latest committed row (docs/data/speed.jsonl) of the same ref / mode / input."""
import json, sys
floor = {}
for l in open("docs/data/speed.jsonl"):
    r = json.loads(l)
    floor[(r.get("ref"), r.get("mode"), r.get("input"))] = r
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if "ms" not in r: continue
        b = floor.get((r["ref"], r["mode"], r.get("input")), {})
        d = (r["ms"] / b["ms"] - 1) * 100 if b.get("ms") else float("nan")
        print(f"{r['ref']:22s} {r['mode']:8s} {r.get('input')!s:10s} {b.get('ms')} -> {r['ms']} ({d:+.1f} %)  peak {b.get('peak_alloc_mb')}/{b.get('peak_reserved_mb')} -> {r.get('peak_alloc_mb')}/{r.get('peak_reserved_mb')}  first {b.get('first_call_s')} -> {r.get('first_call_s')}")
