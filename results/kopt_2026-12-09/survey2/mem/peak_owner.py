"""Who owns the peak: live CUDA tensors at the peak of one warm call, grouped by allocating frame (fastforks frames)."""
import collections, importlib, pickle, sys
sys.path.insert(0, "tools")
import speed_check as sc
import torch

ref, mode, label = sys.argv[1], sys.argv[2], sys.argv[3]
job = next(j for j in sc.jobs([ref]) if j["mode"] == mode)
inp = next(i for i in job["inputs"] if i["label"] == label)
task = importlib.import_module(f"fastforks.{job['task']}")
m = task.load(ref, mode=mode, device="cuda"); torch.cuda.synchronize()
a, k = sc.lib_inputs(m, job["task"], ref, inp)
with torch.inference_mode():
    for _ in range(3):
        m(*a, **k)
torch.cuda.synchronize()
base = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
torch.cuda.memory._record_memory_history(max_entries=200000)
with torch.inference_mode():
    out = m(*a, **k)
torch.cuda.synchronize()
peak = torch.cuda.max_memory_allocated()
snap = torch.cuda.memory._snapshot()
torch.cuda.memory._record_memory_history(enabled=None)
print(f"== {ref} {mode} {label}: before call {base / 2**20:.0f} MiB, peak {peak / 2**20:.0f} MiB")
# replay the trace to find the live set at the peak
live, cur, best, best_set = {}, base, 0, None
events = [e for dev in snap["device_traces"] for e in dev]
for e in events:
    if e["action"] == "alloc":
        live[e["addr"]] = e; cur += e["size"]
    elif e["action"] == "free_completed" and e["addr"] in live:
        cur -= live.pop(e["addr"])["size"]
    if cur > best:
        best, best_set = cur, dict(live)
def where(e):
    fr = [f for f in e.get("frames", []) if "fastforks" in f["filename"]]
    return f"{fr[0]['filename'].split('fastforks/')[-1]}:{fr[0]['line']} {fr[0]['name']}" if fr else "?"
groups = collections.Counter()
for e in (best_set or {}).values():
    groups[where(e)] += e["size"]
print(f"replayed peak {best / 2**20:.0f} MiB; call-time tensors live at the peak:")
for w, s in groups.most_common(12):
    print(f"  {s / 2**20:8.1f} MiB  {w}")
