"""Peak / allocated memory per call (1st..5th) of a features model at 224, kernels vs portable; graphs released at the end."""
import sys, torch
from fastforks import features
ref, mode, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.manual_seed(0)
m = features.load(ref, mode=mode, device="cuda")
x = torch.rand(1, 3, size, size, device="cuda")
torch.cuda.synchronize(); base = torch.cuda.memory_allocated() / 2**20
for i in range(5):
    torch.cuda.reset_peak_memory_stats()
    m(x); torch.cuda.synchronize()
    print(f"{ref} {mode} {size} call {i+1}: peak {torch.cuda.max_memory_allocated()/2**20 - base:+.0f} MiB over weights, "
          f"allocated after {torch.cuda.memory_allocated()/2**20 - base:+.0f}, reserved {torch.cuda.memory_reserved()/2**20:.0f}")
r = getattr(m, "_runner", m)
print("runner:", type(r).__name__, [a for a in dir(r) if "graph" in a.lower()][:5])
