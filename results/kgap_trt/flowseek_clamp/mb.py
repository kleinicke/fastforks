"""cudnn_hacc conv + bias then a separate relu_ vs the fused conv + bias + ReLU plan (flowseek-t 1080p shapes).
Median of 5 rounds x 20 calls (CUDA events), 3 warm-ups; plan engines; max |diff| fused vs separate."""
import statistics

import torch

from fastforks.kernels import cudnn_hacc

dev = torch.device("cuda")
cudnn_hacc.load(dev)
inst = cudnn_hacc._instance()
SHAPES = [  # (B, Cin, H, W, Cout, stride)
    (2, 64, 540, 960, 64, 1), (1, 64, 540, 960, 64, 1), (1, 64, 540, 960, 128, 2), (1, 128, 270, 480, 128, 1),
    (2, 128, 270, 480, 128, 1), (2, 128, 270, 480, 256, 2), (2, 256, 135, 240, 256, 1), (1, 256, 135, 240, 256, 1),
    (1, 256, 135, 240, 192, 1), (1, 128, 135, 240, 64, 1), (1, 256, 135, 240, 126, 1),
]


def timed(fn):
    for _ in range(3):
        fn()
    rounds = []
    for _ in range(5):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            fn()
        e.record()
        torch.cuda.synchronize()
        rounds.append(s.elapsed_time(e) / 20)
    return statistics.median(rounds)


torch.manual_seed(0)
for b, ci, h, w, co, st in SHAPES:
    x = torch.randn(b, ci, h, w, device=dev, dtype=torch.half).contiguous(memory_format=torch.channels_last)
    wt = (torch.randn(co, ci, 3, 3, device=dev) / (3 * ci**0.5)).half().contiguous(memory_format=torch.channels_last)
    bias = torch.randn(co, device=dev, dtype=torch.half) * 0.1
    sep = lambda: cudnn_hacc.conv_half_acc(x, wt, bias, (1, 1), (st, st), fuse_bias=True).relu_()  # noqa: E731
    fus = lambda: cudnn_hacc.conv_half_acc(x, wt, bias, (1, 1), (st, st), fuse_bias=True, relu=True)  # noqa: E731
    a, f = sep(), fus()
    plans = {k[0]: v for k, v in inst._plans.items() if k[1] == x.shape and k[2] == wt.shape}
    names = {k: (v.engine, v.relu) for k, v in plans.items() if v is not None}
    d = (a.float() - f.float()).abs().max().item()
    ts, tf = timed(sep), timed(fus)
    print(f"{(b, ci, h, w, co, st)!s:32s} sep {ts:.3f} fused {tf:.3f} ms ({tf / ts - 1:+.1%}) maxdiff {d:.3g} {names}")
