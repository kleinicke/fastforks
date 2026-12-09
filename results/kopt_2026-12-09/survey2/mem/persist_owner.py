"""What stays allocated between calls: live CUDA blocks after load + 3 warm calls, grouped by allocating frame."""
import collections, importlib, sys
sys.path.insert(0, "tools")
import speed_check as sc
import torch

ref, mode, label = sys.argv[1], sys.argv[2], sys.argv[3]
job = next(j for j in sc.jobs([ref]) if j["mode"] == mode)
inp = next(i for i in job["inputs"] if i["label"] == label)
task = importlib.import_module(f"fastforks.{job['task']}")
torch.cuda.init()
torch.cuda.memory._record_memory_history(max_entries=500000)
m = task.load(ref, mode=mode, device="cuda"); torch.cuda.synchronize()
after_load = torch.cuda.memory_allocated()
a, k = sc.lib_inputs(m, job["task"], ref, inp)
with torch.inference_mode():
    for _ in range(3):
        m(*a, **k)
torch.cuda.synchronize()
snap = torch.cuda.memory._snapshot()
print(f"== {ref} {mode} {label}: after load {after_load / 2**20:.0f} MiB, after 3 calls {torch.cuda.memory_allocated() / 2**20:.0f} MiB")
def where(fr):
    fr = [f for f in fr if "fastforks" in f["filename"] and "site-packages" not in f["filename"]]
    return " < ".join(f"{f['filename'].split('fastforks/')[-1]}:{f['line']} {f['name']}" for f in fr[:2]) if fr else "?"
groups = collections.Counter()
for seg in snap["segments"]:
    for b in seg["blocks"]:
        if b["state"] == "active_allocated":
            groups[where(b.get("frames", []))] += b["size"]
for w, s in groups.most_common(14):
    print(f"  {s / 2**20:8.1f} MiB  {w}")
