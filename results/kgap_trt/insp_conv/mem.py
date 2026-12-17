"""Where nhwc.py's extra peak comes from: per-call peak over the allocation at entry (eager, 1080x1920 input).
usage: mem.py REF VARIANT"""
import os, sys, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
sys.path.insert(0, os.path.dirname(__file__))
import nhwc
from fastforks.matting.models.inspyrenet.net.modules.context_module import PAA_e
from fastforks.matting.models.inspyrenet.net.modules.decoder_module import PAA_d
warnings.filterwarnings("ignore")
ref, v = sys.argv[1], int(sys.argv[2])
P = {}


def wrap(name, fn):
    def run(*a, **k):
        torch.cuda.synchronize()
        a0 = torch.cuda.memory_allocated()
        p0 = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        d = (torch.cuda.max_memory_allocated() - a0) / 2**20
        ab = torch.cuda.max_memory_allocated() / 2**20
        shape = tuple(a[1].shape) if len(a) > 1 and hasattr(a[1], "shape") else ""
        key = f"{name} {shape}"
        P[key] = (max(P.get(key, (0, 0))[0], d), ab, a0 / 2**20)
        return out
    return run


nhwc._paa_e = wrap("nhwc_paa_e", nhwc._paa_e)
nhwc._paa_d = wrap("nhwc_paa_d", nhwc._paa_d)
nhwc._attn2 = wrap("attn2", nhwc._attn2)
PAA_e.forward = wrap("paa_e", PAA_e.forward)
PAA_d.forward = wrap("paa_d", PAA_d.forward)
from fastforks.matting.models.inspyrenet import model as im
im._sica = wrap("sica", im._sica)
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graph_policy="off")
nhwc.install(m._runner, v)
args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
with torch.inference_mode():
    for _ in range(2):
        m(*args, **kw)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    P.clear()
    m(*args, **kw)
    torch.cuda.synchronize()
print(f"{ref} v{v}: resident {base/2**20:.0f} MiB")
for k, (d, ab, a0) in P.items():
    print(f"  {k}: entry {a0:.0f} +{d:.0f} MiB (abs {ab:.0f})")
print(f"  total peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
