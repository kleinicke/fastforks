"""Call sites (count) of torch functions matching a pattern and of cnn_kernels launches in one kernels call.
usage: sites.py REF H W PATTERN[,PATTERN..]"""
import sys
import traceback
import warnings
from collections import Counter

import torch
from torch.overrides import TorchFunctionMode

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.shared import cnn_kernels

warnings.filterwarnings("ignore")
ref, h, w, pats = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
sites = Counter()


def where():
    fr = [f for f in traceback.extract_stack()[:-2] if "/src/fastforks/" in f.filename and "_core/model.py" not in f.filename]
    return " < ".join(f"{f.filename.split("/src/fastforks/")[-1]}:{f.lineno}" for f in fr[-3:][::-1])


class Mode(TorchFunctionMode):
    def __torch_function__(self, func, types, a=(), k=None):
        name = getattr(func, "__name__", str(func))
        if any(p in name for p in pats):
            sites[(name, where())] += 1
        return func(*a, **(k or {}))


orig = cnn_kernels.kernels


def wrapped(dev):
    lib = orig(dev)

    class L:
        def __getattr__(self, n):
            return getattr(lib, n)

        def launch(self, name, *x, **y):
            if any(p in name for p in pats):
                sites[(name, where())] += 1
            return lib.launch(name, *x, **y)

    return L()


cnn_kernels.kernels = wrapped
with torch.inference_mode():
    m(*args, **kw)
    torch.cuda.synchronize()
    sites.clear()
    if hasattr(m._runner, "_graphs"):
        m._runner._graphs.enabled = False
    with Mode():
        m(*args, **kw)
for (n, s), c in sites.most_common(int(sys.argv[5]) if len(sys.argv) > 5 else 30):
    print(f"{c:4d}x {n} {s}")
