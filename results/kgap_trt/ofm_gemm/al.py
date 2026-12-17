"""Which GEMMs of a model's kernels-mode call get misaligned operands (cuBLAS `align2` / `align4` kernels): every
mm / addmm / bmm / baddbmm / linear / matmul in one call with its shapes, strides, pointer alignment (bytes mod 16) and
the first fastforks / transformers frames; plus the profiler's GEMM kernels per parent op. usage: al.py REF H W"""
import collections
import os
import sys
import traceback
import warnings

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

import fastforks
from fastforks._core import cards as _c
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
if os.environ.get("SEGON"):
    _o = _c.ModelCard.kernel_libs_on
    _x = tuple(os.environ["SEGON"].split(","))
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *_x)
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(int(sys.argv[2]), int(sys.argv[3])))
OPS = {"mm", "addmm", "bmm", "baddbmm", "_addmm_activation", "linear", "matmul", "addbmm"}
rows = collections.Counter()


def desc(t):
    if not isinstance(t, torch.Tensor):
        return None
    return f"{tuple(t.shape)}s{tuple(t.stride())}o{t.storage_offset()}p{t.data_ptr() % 16}{str(t.dtype)[6:]}"


class Log(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, a=(), k=None):
        name = func.__name__.split(".")[0]
        if name in OPS:
            st = [f"{os.path.basename(f.filename)}:{f.lineno}" for f in traceback.extract_stack()
                  if ("fastforks" in f.filename or "transformers" in f.filename) and "_python_dispatch" not in f.filename]
            rows[(name, " ".join(d for d in map(desc, a) if d), " < ".join(st[::-1][:3]))] += 1
        return func(*a, **(k or {}))


with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    with Log():
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()


def bad(d):  # a 2-D-ish operand whose leading stride or pointer is not 16-byte aligned (fp16: 8 elements)
    import re
    for t in re.findall(r"\(([^)]*)\)s\(([^)]*)\)o\d+p(\d+)", d):
        strides = [int(x) for x in t[1].split(",") if x.strip()]
        if int(t[2]) % 16 or any(s % 8 and s != 1 for s in strides):
            return True
    return False


print(f"## {sys.argv[1:]} GEMM calls (count, op, operands shape s stride o offset p ptr%16, frames); * = misaligned")
for (n, d, st), c in sorted(rows.items(), key=lambda kv: -kv[1]):
    print(f"{'*' if bad(d) else ' '} {c:3d}x {n} {d}\n        {st}")
agg = collections.defaultdict(lambda: [0.0, 0])
for e in p.events():
    for k in getattr(e, "kernels", []):
        if "gemm" in k.name.lower():
            key = (k.name[k.name.find("gemm"):][:60], e.name, str(e.input_shapes)[:160])
            agg[key][0] += k.duration
            agg[key][1] += 1
print("## GEMM kernels by parent op")
for (k, pn, sh), (us, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
    print(f"{us / 1e3:7.2f} ms {c:3d}x {k} <- {pn} {sh}")
