"""Per ref: time of cudnn_hacc convs whose input channels are not a multiple of 8 (kernels mode, one warm call)."""
import json
import sys
import warnings
from collections import defaultdict

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import cudnn_hacc

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
rec = []
orig = cudnn_hacc.CudnnHalfConv.conv


def conv(self, x, wt, *a, **k):
    if torch.cuda.is_current_stream_capturing():
        return orig(self, x, wt, *a, **k)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    y = orig(self, x, wt, *a, **k)
    e.record()
    rec.append((tuple(x.shape), tuple(wt.shape), s, e))
    return y


cudnn_hacc.CudnnHalfConv.conv = conv
for ref in sys.argv[3:]:
    try:
        m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(h, w))
        with torch.inference_mode():
            m(*args, **kw)
            torch.cuda.synchronize()
            rec.clear()
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            m(*args, **kw)
            t1.record()
            torch.cuda.synchronize()
        tot = t0.elapsed_time(t1)
        allc = sum(s.elapsed_time(e) for *_, s, e in rec)
        odd = defaultdict(float)
        for xs, ws, s, e in rec:
            if xs[1] % 8:
                odd[f"{xs}->{ws[0]}k{ws[2:]}"] += s.elapsed_time(e)
        top = sorted(odd.items(), key=lambda t: -t[1])[:6]
        print(json.dumps({"ref": ref, "input": f"{h}x{w}", "wall_ms": round(tot, 2), "hacc_ms": round(allc, 2),
                          "oddc_ms": round(sum(odd.values()), 2), "top": [(k, round(v, 2)) for k, v in top]}), flush=True)
        del m
        rec.clear()
        torch.cuda.empty_cache()
    except Exception as ex:  # noqa: BLE001
        print(json.dumps({"ref": ref, "error": repr(ex)[:200]}), flush=True)
