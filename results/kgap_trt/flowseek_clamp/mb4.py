"""flowseek-t 1080p BasicBlock convs: current (cudnn_hacc + fused bias, relu_ / + residual + relu as torch ops) vs
fvm_conv (conv_ops.conv_fused: conv + bias + ReLU, batched) vs cutlass_conv (cnn_kernels.conv_fused, per image).
mb4: the head / motion-encoder conv + ReLU shapes (conv1 columns only matter).
conv1 = conv + bias + ReLU; conv2 = the block tail relu(x + relu(conv + bias)) (x >= 0: fvm = relu(conv) + x).
Median of 5 rounds x 20 calls (CUDA events), 3 warm-ups; max |diff| vs current."""
import statistics

import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc, raft_flow
from fastforks.shared import cnn_kernels as ck

dev = torch.device("cuda")
ck.load(dev)
raft_flow.load(dev)
CL = torch.channels_last
SHAPES = [  # (B, Cin, H, W, Cout, stride): merge_head convs 1-2, flow_head / upsample_weight conv 1, motion encoder
    (1, 64, 1080, 1920, 96, 2), (1, 96, 540, 960, 128, 2), (1, 256, 135, 240, 256, 1), (1, 256, 135, 240, 192, 1),
    (1, 128, 135, 240, 64, 1),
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


def per_image(m, x, t, act, res=None):
    ys = [ck.conv_fused(m, x[i : i + 1], None, t, act, res=None if res is None else res[i : i + 1])
          for i in range(x.shape[0])]
    return ys[0] if len(ys) == 1 else torch.cat(ys)


torch.manual_seed(0)
for b, ci, h, w, co, st in SHAPES:
    x = torch.randn(b, ci, h, w, device=dev).relu().half().contiguous(memory_format=CL)
    m = torch.nn.Conv2d(ci, co, 3, st, 1).to(dev)
    m.weight.data = (torch.randn_like(m.weight) / (3 * ci**0.5)).half().contiguous(memory_format=CL)
    bias = (torch.randn(co, device=dev) * 0.1).half()
    t = bias.float()
    ho, wo = (h - 1) // st + 1, (w - 1) // st + 1
    res = torch.randn(b, co, ho, wo, device=dev).relu().half().contiguous(memory_format=CL)
    hacc = lambda: cudnn_hacc.conv_half_acc(x, m.weight, bias, (1, 1), (st, st), fuse_bias=True)  # noqa: E731
    fns = {
        "cur1": lambda: hacc().relu_(),
        "fvm1": lambda: conv_ops.conv_fused(x, m.weight, bias, None, (1, 1), (st, st), 1),
        "cut1": lambda: per_image(m, x, t, 1),
        "cur3": lambda: raft_flow.bias_res_relu_(hacc().relu_(), None, res),
        "fvm3": lambda: conv_ops.conv_fused(x, m.weight, bias, None, (1, 1), (st, st), 1).add_(res),
        "cut3": lambda: per_image(m, x, t, 3, res),
    }
    out = {k: f() for k, f in fns.items()}
    tm = {k: timed(f) for k, f in fns.items()}
    d = {k: (out[k].float() - out["cur" + k[-1]].float()).abs().max().item() for k in out if not k.startswith("cur")}
    print(f"{(b, ci, h, w, co, st)!s:28s} " + " ".join(f"{k} {tm[k]:.3f}" for k in fns)
          + " | maxdiff " + " ".join(f"{k} {v:.3g}" for k, v in d.items()))
