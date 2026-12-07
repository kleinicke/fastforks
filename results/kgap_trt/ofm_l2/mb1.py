"""OneFormer (kernels + mask_up) whole call vs the post-processing row chunk `_ROW_CHUNK` (elements of one mask strip):
small strips keep mask strip + scores in L2 between mask_up, the class GEMM and the argmax. Time: median of 3 rounds x
median of 5 after 3 warm-ups; labels vs the default chunk. usage: mb1.py H W"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.segmentation.models.oneformer import model as om

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "mask_up")
m = fastforks.load("oneformer-swinl-ade20k", mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
default = om._ROW_CHUNK
with torch.inference_mode():
    ref = m(*args, **kw).labels
    for chunk in (default, default >> 1, default >> 2, default >> 3, default >> 4, default >> 5):
        om._ROW_CHUNK = chunk
        for _ in range(3):
            m(*args, **kw)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        meds = []
        for _ in range(3):
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                out = m(*args, **kw).labels
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            meds.append(statistics.median(ts))
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        print(f"chunk {chunk:>9d} rows {max(1, chunk // (250 * w)):4d}: {statistics.median(meds)*1e3:.2f} ms "
              f"rounds {[round(x*1e3, 2) for x in meds]} peak+{peak:.0f} MiB differing {(out != ref).sum().item()}", flush=True)
print(torch.cuda.get_device_name(), torch.__version__)
