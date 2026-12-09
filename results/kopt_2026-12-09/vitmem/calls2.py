"""Resident memory after build and per-call peak over it (kernels vs portable) for any task model; uint8 image input."""
import gc, importlib, sys, torch
task, ref, mode, h, w = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
torch.manual_seed(0)
torch.cuda.synchronize(); z = torch.cuda.memory_allocated()
m = importlib.import_module(f"fastforks.{task}").load(ref, mode=mode, device="cuda")
torch.cuda.synchronize(); gc.collect(); built = torch.cuda.memory_allocated()
x = torch.randint(0, 255, (3, h, w), dtype=torch.uint8, device="cuda")
print(f"{ref} {mode} {h}x{w}: resident after build {(built - z)/2**20:.0f} MiB")
for i in range(3):
    torch.cuda.reset_peak_memory_stats()
    m(x); torch.cuda.synchronize()
    print(f"  call {i+1}: peak +{(torch.cuda.max_memory_allocated() - built)/2**20:.0f} MiB over build, "
          f"allocated after +{(torch.cuda.memory_allocated() - built)/2**20:.0f}")
by = {}
for o in gc.get_objects():
    try:
        if isinstance(o, torch.Tensor) and o.is_cuda and o.numel() >= 2**18:
            by[o.untyped_storage().data_ptr()] = (tuple(o.shape), str(o.dtype).split(".")[1], o.untyped_storage().nbytes())
    except Exception:
        pass
agg = {}
for sh, dt, n in by.values():
    a = agg.setdefault((sh, dt), [0, 0]); a[0] += 1; a[1] += n
for (sh, dt), (c, n) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:8]:
    print(f"    {c:3d} x {sh} {dt}: {n/2**20:.0f} MiB")
