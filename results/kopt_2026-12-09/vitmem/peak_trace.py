"""Allocations live at the per-call peak (memory history), grouped by the innermost fastforks frame."""
import importlib, sys, torch
task, ref, mode, h, w = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
m = importlib.import_module(f"fastforks.{task}").load(ref, mode=mode, device="cuda")
x = torch.randint(0, 255, (3, h, w), dtype=torch.uint8, device="cuda")
m(x); m(x); torch.cuda.synchronize()
torch.cuda.memory._record_memory_history(max_entries=400000)
m(x); torch.cuda.synchronize()
snap = torch.cuda.memory._snapshot()
torch.cuda.memory._record_memory_history(enabled=None)
tr = [e for dev in snap["device_traces"] for e in dev]
live, cur, best, best_live = {}, 0, 0, {}
for e in tr:
    if e["action"] == "alloc":
        live[e["addr"]] = e; cur += e["size"]
        if cur > best: best, best_live = cur, dict(live)
    elif e["action"] == "free_completed" and e["addr"] in live:
        cur -= live.pop(e["addr"])["size"]
def where(e):
    fr = [f for f in e.get("frames", []) if "fastforks" in f["filename"]]
    return " <- ".join(f"{f['filename'].split('fastforks/')[-1]}:{f['line']}:{f['name']}" for f in fr[:3]) or "?"
g = {}
for e in best_live.values():
    k = where(e); a = g.setdefault(k, [0, 0]); a[0] += 1; a[1] += e["size"]
print(f"{ref} {mode}: peak of call-local allocations {best/2**20:.0f} MiB")
for k, (c, n) in sorted(g.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"  {n/2**20:7.1f} MiB {c:3d}x  {k}")
