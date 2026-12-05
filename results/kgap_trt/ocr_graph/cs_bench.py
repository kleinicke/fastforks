"""ocr_levels.conv_small GPU ms on the PP-HGNetV2 stem shapes; `save DIR` / `cmp DIR` stores / compares the outputs
(bit-equality across kernel builds). usage: cs_bench.py [save|cmp DIR]"""
import sys
from pathlib import Path

import torch

from fastforks.kernels import ocr_levels

CL = torch.channels_last
SHAPES = [  # (n, ci, h, w, co, k, stride, pad, out, act)
    (1, 3, 1088, 1920, 64, 3, 2, 1, (544, 960), 1),  # v6-medium det stem
    (1, 3, 1088, 1920, 24, 3, 2, 1, (544, 960), 1),  # v6-small det stem
    (1, 3, 1088, 1920, 16, 3, 2, 1, (544, 960), 1),  # v6-tiny det stem
    (1, 24, 544, 960, 12, 2, 1, 0, (544, 960), 1),  # v6-small det 2x2 SAME
    (1, 12, 544, 960, 24, 2, 1, 0, (544, 960), 1),
    (6, 3, 48, 960, 48, 3, 2, 1, (24, 480), 1),  # v6-small rec stem
    (6, 3, 48, 960, 24, 3, 2, 1, (24, 480), 5),  # v6-tiny rec stem (gelu)
]
g = torch.Generator().manual_seed(0)
outs = []
for n, ci, h, w, co, k, st, pad, out, act in SHAPES:
    x = torch.randn(n, ci, h, w, generator=g).cuda().half().contiguous(memory_format=CL)
    wt = (torch.randn(co, ci, k, k, generator=g) / k).cuda().half().contiguous(memory_format=CL)
    b = torch.randn(co, generator=g).cuda().half()
    f = lambda: ocr_levels.conv_small(x, wt, b, stride=(st, st), pad=(pad, pad), out=out, act=act)  # noqa: E731
    for _ in range(3):
        y = f()
    ts = []
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            f()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / 20)
    outs.append(y.cpu())
    print(f"{n}x{ci}x{h}x{w} -> {co} k{k} s{st} act{act}: {sorted(ts)[1]:.3f} ms")
if len(sys.argv) > 2:
    p = Path(sys.argv[2]) / "cs_out.pt"
    if sys.argv[1] == "save":
        torch.save(outs, p)
    else:
        ref = torch.load(p)
        print("bit-equal:", [torch.equal(a, b) for a, b in zip(outs, ref, strict=True)])
