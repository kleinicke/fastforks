"""Survey docs/data/speed.jsonl (RTX 5060 Ti, latest row per ref/mode/input): kernels vs portable ties/losses, peak memory, first call."""
import json, collections, sys
rows = [json.loads(l) for l in open("docs/data/speed.jsonl")]
rows = [r for r in rows if "5060" in r.get("gpu", "") and r.get("ms")]
last = {}
for r in rows:
    k = (r["ref"], r["mode"], r["input"])
    if k not in last or r["date"] >= last[k]["date"]:
        last[k] = r
by = collections.defaultdict(dict)
for (ref, mode, inp), r in last.items():
    by[(ref, inp)][mode] = r
TASKS = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
out = []
for (ref, inp), m in by.items():
    k, p = m.get("kernels"), m.get("portable")
    if not k or not p:
        continue
    task = k.get("task") or p.get("task") or "?"
    if TASKS and task not in TASKS:
        continue
    fk = (k.get("first_call_s") or 0) - k["ms"] / 1000
    out.append(dict(task=task, ref=ref, inp=inp, k=k["ms"], p=p["ms"], r=k["ms"] / p["ms"],
                    ka=k.get("peak_alloc_mb"), pa=p.get("peak_alloc_mb"), kr=k.get("peak_reserved_mb"), pr=p.get("peak_reserved_mb"),
                    fk=round(fk, 2), fp=round((p.get("first_call_s") or 0) - p["ms"] / 1000, 2), lk=k.get("load_s"), date=k["date"]))
print(f"{len(out)} ref/size pairs with kernels+portable")
print("\n== kernels >= 0.97 x portable (ties/losses), by task")
for o in sorted([o for o in out if o["r"] >= 0.97], key=lambda o: (o["task"], -o["r"])):
    print(f'{o["task"]:24s} {o["ref"]:36s} {o["inp"]:>10s} k {o["k"]:8.2f} p {o["p"]:8.2f} r {o["r"]:.2f} mem k/p {o["ka"]}/{o["pa"]}')
print("\n== kernels peak alloc > 1.15 x portable")
for o in sorted([o for o in out if o["ka"] and o["pa"] and o["ka"] > 1.15 * o["pa"] and o["ka"] - o["pa"] > 50], key=lambda o: -(o["ka"] - o["pa"]))[:40]:
    print(f'{o["task"]:24s} {o["ref"]:36s} {o["inp"]:>10s} alloc k/p {o["ka"]}/{o["pa"]} reserved {o["kr"]}/{o["pr"]} ms {o["k"]:.1f}/{o["p"]:.1f}')
print("\n== first-call excess (first_call_s - ms) kernels > 1.5 s")
for o in sorted([o for o in out if o["fk"] > 1.5], key=lambda o: -o["fk"])[:50]:
    print(f'{o["task"]:24s} {o["ref"]:36s} {o["inp"]:>10s} first excess k {o["fk"]:6.2f}s p {o["fp"]:6.2f}s load {o["lk"]} ms {o["k"]:.1f}')
print("\n== portable first-call excess > 1.5 s")
for o in sorted([o for o in out if o["fp"] > 1.5], key=lambda o: -o["fp"])[:30]:
    print(f'{o["task"]:24s} {o["ref"]:36s} {o["inp"]:>10s} first excess p {o["fp"]:6.2f}s k {o["fk"]:6.2f}s ms {o["p"]:.1f}')
print("\n== best fastforks mode peak alloc > upstream peak alloc (same input)")
for (ref, inp), m in by.items():
    u = m.get("upstream"); best = [m[x] for x in ("kernels", "portable") if x in m]
    if not u or not best or not u.get("peak_alloc_mb"):
        continue
    lo = min(b.get("peak_alloc_mb") or 1e9 for b in best)
    if lo > 1.05 * u["peak_alloc_mb"] and lo - u["peak_alloc_mb"] > 30:
        print(f'{(best[0].get("task") or "?"):24s} {ref:36s} {inp:>10s} min ff alloc {lo} upstream {u["peak_alloc_mb"]} ({u["date"]})')
print("\n== load_s kernels > 5 s (latest rows)")
for o in sorted([o for o in out if (o["lk"] or 0) > 5], key=lambda o: -o["lk"])[:20]:
    print(f'{o["task"]:24s} {o["ref"]:36s} load {o["lk"]} date {o["date"]}')
