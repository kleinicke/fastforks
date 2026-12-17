"""Peak memory of locotrack kernels on the bench input, with / without the fused initial (diagnostic).

python results/kgap2/loco_mem.py REF {fused|torch}
"""

import sys

import torch

from fastforks import tracking
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import override

ref, which = sys.argv[1:3]
m = tracking.load(ref, mode="kernels", device="cuda")
if which == "torch":
    from fastforks.tracking.models.locotrack.net.locotrack import LocoTrack

    net = next(v.net for v in vars(m).values() if hasattr(v, "net"))
    override(net, LocoTrack.initial, "initial")
args, kw = bench_inputs(m, BenchSize(480, 854, 8))
torch.cuda.synchronize()
print("after load: alloc", torch.cuda.memory_allocated() >> 20, "reserved", torch.cuda.memory_reserved() >> 20)
for i in range(4):
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        m(*args, **kw)
    torch.cuda.synchronize()
    print(
        f"call {i}: peak alloc", torch.cuda.max_memory_allocated() >> 20, "reserved", torch.cuda.memory_reserved() >> 20
    )
torch.cuda.synchronize()
base = torch.cuda.memory_allocated() >> 20
torch.cuda.reset_peak_memory_stats()
with torch.inference_mode():
    m(*args, **kw)
torch.cuda.synchronize()
print(
    ref,
    which,
    "base",
    base,
    "peak alloc",
    torch.cuda.max_memory_allocated() >> 20,
    "reserved",
    torch.cuda.max_memory_reserved() >> 20,
)
