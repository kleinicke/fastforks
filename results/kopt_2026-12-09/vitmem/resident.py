"""Resident CUDA memory after build (kernels vs portable) and the largest CUDA tensors not owned by the network."""
import gc, sys, torch
from fastforks import features
ref, mode = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
m = features.load(ref, mode=mode, device="cuda")
x = torch.rand(1, 3, 224, 224, device="cuda")
m(x); torch.cuda.synchronize()
gc.collect()
alloc = torch.cuda.memory_allocated() / 2**20
own = {}
net = getattr(m, "net", None) or getattr(getattr(m, "_runner", None), "net", None)
seen = {}
for o in gc.get_objects():
    try:
        if isinstance(o, torch.Tensor) and o.is_cuda:
            s = o.untyped_storage()
            seen[s.data_ptr()] = max(seen.get(s.data_ptr(), 0), s.nbytes())
    except Exception:
        pass
tot = sum(seen.values()) / 2**20
print(f"{ref} {mode}: allocated {alloc:.0f} MiB, python-visible storages {tot:.0f} MiB ({len(seen)})")
# group visible tensors by shape
by = {}
for o in gc.get_objects():
    try:
        if isinstance(o, torch.Tensor) and o.is_cuda and o.numel() > 2**20:
            k = (tuple(o.shape), str(o.dtype), o.untyped_storage().data_ptr())
            by[k] = o.untyped_storage().nbytes()
    except Exception:
        pass
agg = {}
for (sh, dt, _), n in by.items():
    a = agg.setdefault((sh, dt), [0, 0]); a[0] += 1; a[1] += n
for (sh, dt), (c, n) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"  {c:4d} x {sh} {dt}: {n/2**20:.0f} MiB")
