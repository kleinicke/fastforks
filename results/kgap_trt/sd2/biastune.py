"""Per geometry of one model call: the first precompiled conv + bias plan (what `fuse_bias` uses) vs the fastest one.

usage: biastune.py REF H W [OUT.json]  -> one line per geometry (calls, first-plan ms, best ms, names) and the weighted sums;
"acc": the fastest plan whose mean |error| vs float32 torch is at most 1.1x the first plan's
"""

import collections
import json
import statistics
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import synthetic_image
from fastforks.kernels import cudnn_hacc
from fastforks.kernels.cudnn_hacc import _backend as B

warnings.filterwarnings("ignore")
ref, hh, ww = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = torch.device("cuda")
seen = collections.Counter()
orig = cudnn_hacc.CudnnHalfConv.conv


def rec(self, x, w, b, padding, stride, dilation=None, **kw):
    if kw.get("fuse_bias") and b is not None:
        seen[(tuple(x.shape), tuple(w.shape), tuple(padding), tuple(stride), tuple(dilation or (1, 1)))] += 1
    return orig(self, x, w, b, padding, stride, dilation, **kw)


cudnn_hacc.CudnnHalfConv.conv = rec
m = fastforks.load(ref, mode="kernels", device="cuda")
img = synthetic_image(hh, ww, dev)
with torch.inference_mode():
    m(img)
cudnn_hacc.CudnnHalfConv.conv = orig
inst = cudnn_hacc._instance()
h = inst.handle
B.set_stream(h, torch.cuda.current_stream().cuda_stream)
cl = torch.channels_last


def t_plan(p, ptrs):
    vp = B.pack(ptrs)
    for _ in range(2):
        B.execute(h, p, vp)
    ts = []
    for _ in range(7):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        B.execute(h, p, vp)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


tot_first = tot_best = tot_acc = 0.0
dump = []
for (xs, wsh, pad, st, dil), n in sorted(seen.items(), key=lambda kv: -kv[1] * kv[0][0][2] * kv[0][0][3] * kv[0][1][0]):
    x = torch.randn(xs, device=dev, dtype=torch.float16).contiguous(memory_format=cl)
    w = (torch.randn(wsh, device=dev, dtype=torch.float16) / 30).contiguous(memory_format=cl)
    b = torch.randn(wsh[0], device=dev, dtype=torch.float16)
    yshape = cudnn_hacc._out_shape(x, w, pad, st, dgrad=False, dilation=list(dil))
    y = torch.empty(yshape, device=dev, dtype=torch.float16, memory_format=cl)
    g = B.op_graph(
        h,
        x=(list(x.shape), list(x.stride())),
        w=(list(w.shape), list(w.stride())),
        y=(yshape, list(y.stride())),
        padding=list(pad),
        stride=list(st),
        dilation=list(dil),
        uids=(1, 2, 3),
        dgrad=False,
        bias=(4, 5),
    )
    want = F.conv2d(x.float(), w.float(), b.float(), list(st), list(pad), list(dil))
    rows = []
    for cfg in B.heuristics(g, B.HEUR_A):
        eng, notes = B.engine_info(cfg)
        if eng in (0, 8, 28) or B.RUNTIME_COMPILATION in notes:
            continue
        try:
            p, wsb = B.plan(h, cfg)
        except B.CudnnError:
            continue
        work = torch.empty(max(wsb, 1), device=dev, dtype=torch.uint8)
        ms = t_plan(p, (x.data_ptr(), w.data_ptr(), y.data_ptr(), b.data_ptr(), work.data_ptr()))
        rows.append((ms, wsb, B.name(eng, B.knobs(cfg)), float((y.float() - want).abs().mean())))
    if not rows:
        print(xs, wsh, "no bias plan")
        continue
    dump.append({"x": list(xs), "w": list(wsh), "stride": list(st), "calls": n,
                 "plans": [{"ms": round(r[0], 4), "ws": r[1], "name": r[2], "err": r[3]} for r in rows]})
    first, best = rows[0], min(rows)
    acc = min(r for r in rows if r[1] <= first[1] and r[3] <= 1.1 * first[3])
    tot_first += n * first[0]
    tot_best += n * best[0]
    tot_acc += n * acc[0]
    print(f"{n:3d}x x{list(xs)} w{list(wsh)} s{st}: first {first[0]:.3f} ({first[2]}, ws {first[1]}) best {best[0]:.3f}"
          f" ({best[2]}, ws {best[1]}, err x{best[3] / first[3]:.2f}) acc {acc[0]:.3f} of {len(rows)}")
    sys.stdout.flush()
print(f"weighted sum: first {tot_first:.2f} ms, best {tot_best:.2f} ms, acc {tot_acc:.2f} ms")
if len(sys.argv) > 4:
    with open(sys.argv[4], "w") as f:
        json.dump(dump, f)
