"""flowseek-t 1080p BasicBlock convs, per image (batch 1): current path (cudnn_hacc conv + fused bias, then relu_ /
raft_flow.bias_res_relu_) vs cutlass_conv through cnn_kernels.conv_fused (act 1: conv + bias + ReLU; act 3: conv +
bias + ReLU + residual + ReLU). Median of 5 rounds x 20 calls (CUDA events), 3 warm-ups; max |diff|."""
import statistics

import torch

from fastforks.kernels import cudnn_hacc, raft_flow
from fastforks.shared import cnn_kernels as ck

dev = torch.device("cuda")
ck.load(dev)
rf = raft_flow.load(dev)
CL = torch.channels_last
SHAPES = [  # (Cin, H, W, Cout, stride)
    (64, 540, 960, 64, 1), (64, 540, 960, 128, 2), (128, 270, 480, 128, 1), (128, 270, 480, 256, 2),
    (256, 135, 240, 256, 1),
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
for ci, h, w, co, st in SHAPES:
    x = torch.randn(1, ci, h, w, device=dev).relu().half().contiguous(memory_format=CL)
    m = torch.nn.Conv2d(ci, co, 3, st, 1).to(dev)
    m.weight.data = (torch.randn_like(m.weight) / (3 * ci**0.5)).half().contiguous(memory_format=CL)
    b = (torch.randn(co, device=dev) * 0.1).half()
    t = b.float()
    ho, wo = (h - 1) // st + 1, (w - 1) // st + 1
    res = torch.randn(1, co, ho, wo, device=dev).relu().half().contiguous(memory_format=CL)
    hacc = lambda: cudnn_hacc.conv_half_acc(x, m.weight, b, (1, 1), (st, st), fuse_bias=True)  # noqa: E731
    cur1 = lambda: hacc().relu_()  # noqa: E731
    new1 = lambda: ck.conv_fused(m, x, None, t, 1)  # noqa: E731
    cur3 = lambda: raft_flow.bias_res_relu_(hacc().relu_(), None, res)  # noqa: E731
    new3 = lambda: ck.conv_fused(m, x, None, t, 3, res=res)  # noqa: E731
    a1, n1, a3, n3 = cur1(), new1(), cur3(), new3()
    ok = n1 is not None and n3 is not None
    d1 = (a1.float() - n1.float()).abs().max().item() if ok else float("nan")
    d3 = (a3.float() - n3.float()).abs().max().item() if ok else float("nan")
    r = [timed(f) for f in (hacc, cur1, new1, cur3, new3)] if ok else [timed(hacc), timed(cur1), 0, timed(cur3), 0]
    print(f"{(ci, h, w, co, st)!s:26s} conv {r[0]:.3f} | +relu {r[1]:.3f} -> cutlass {r[2]:.3f} (d {d1:.3g}) | "
          f"+relu+res+relu {r[3]:.3f} -> cutlass {r[4]:.3f} (d {d3:.3g})")
