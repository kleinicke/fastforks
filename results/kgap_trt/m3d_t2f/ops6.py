"""Sources of the given aten ops in one kernels-mode call (eager, no CUDA graph), with MB moved.

usage: ops.py REF H W OP1,OP2,... (aten names without the aten:: prefix)
"""
import collections, sys, traceback, warnings
import torch, fastforks, fastforks._core.errors
from torch.utils._python_dispatch import TorchDispatchMode
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
try:
    m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
except fastforks._core.errors.UnknownOptionError:  # a model without CUDA graphs
    m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
call = lambda: m(*args, **kw)
with torch.inference_mode():
    for _ in range(3): call()
torch.cuda.synchronize()
n, mb = collections.Counter(), collections.Counter()
OPS = tuple("aten::" + o for o in sys.argv[4].split(","))
class M(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, a=(), kw=None):
        out = func(*a, **(kw or {}))
        if func.name() in OPS and isinstance(out, torch.Tensor):
            fr = [f"{f.filename.split('/src/fastforks/')[-1]}:{f.lineno}" for f in traceback.extract_stack()
                  if "/src/fastforks/" in f.filename][-6:]
            k = (func.name(), " <- ".join(reversed(fr)), tuple(out.shape), str(out.dtype).split(".")[-1])
            n[k] += 1; mb[k] += out.numel() * out.element_size() * 2 / 2**20  # read + write
        return out
with torch.inference_mode(), M(): call()
torch.cuda.synchronize()
print(f"### {ref} {h}x{w}: {sum(n.values())} calls, {sum(mb.values()):.0f} MB moved")
for k, v in sorted(mb.items(), key=lambda kv: -kv[1])[:40]:
    print(f"{v:8.1f} MB {n[k]:3d}x {k[0]:22s} {k[2]} {k[3]}  {k[1]}")
