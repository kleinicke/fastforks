"""Dispatch census of the elementwise / copy ops of one kernels-mode call: count, op, operand shapes / strides /
dtype, MB moved, the fastforks / transformers frames. EXTRA as prof.py. usage: disp.py H W REF"""
import collections
import os
import sys
import traceback
import warnings

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
h, w, ref = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
extra = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *extra)
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
WANT = ("copy", "clone", "contiguous", "add", "clamp", "relu", "cat", "upsample", "group_norm", "_to_copy", "mul", "sigmoid", "div", "where")
rows, mb = collections.Counter(), collections.Counter()


class Mode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = str(func.overloadpacket.__name__)
        if any(k in name for k in WANT):
            ts = [a for a in args if isinstance(a, torch.Tensor)][:2]
            sig = " ".join(f"{tuple(t.shape)}s{t.stride()}{str(t.dtype)[6:]}" for t in ts)
            fr = [f for f in traceback.extract_stack()[:-1] if ("fastforks" in f.filename or "transformers" in f.filename) and "_core" not in f.filename]
            where = " < ".join(f"{f.filename.split('/')[-2]}/{f.filename.split('/')[-1]}:{f.lineno}" for f in fr[::-1][:3])
            key = (name, sig[:150], where)
            rows[key] += 1
            o = out if isinstance(out, torch.Tensor) else None
            mb[key] += sum(t.numel() * t.element_size() for t in ts) / 1e6 + (o.numel() * o.element_size() / 1e6 if o is not None else 0)
        return out


with torch.inference_mode():
    m(*args, **kw)
    torch.cuda.synchronize()
    with Mode():
        m(*args, **kw)
for k, v in sorted(rows.items(), key=lambda kv: -mb[kv[0]])[:45]:
    print(f"{mb[k]:8.1f} MB {v:3d}x {k[0]} {k[1]} | {k[2]}")
