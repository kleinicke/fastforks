"""Microbench: stride-2 4x4 padding-1 transposed conv (no bias), cuDNN fp16-accumulate `deconv_half_acc` vs the 2x2
parity conv (`conv_half_acc`, `shared.up_deconv.parity_weight`) + `sr_ops.deconv_gather`. C -> K channels, input H x W.
Times in us, median of 7 x 20 calls.
"""

import torch

from fastforks.kernels import cudnn_hacc, sr_ops
from fastforks.shared.up_deconv import parity_weight

dev = torch.device("cuda")
sr_ops.load(dev)
CL = torch.channels_last
torch.manual_seed(0)


def t(fn, n=20, r=7):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(r):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / n)
    return sorted(ts)[r // 2]


for c, k, h, w_ in [(32, 32, 540, 960), (64, 64, 270, 480), (64, 64, 540, 960), (128, 128, 270, 480),
                    (128, 128, 128, 128), (128, 64, 270, 480), (256, 256, 135, 240), (256, 128, 135, 240),
                    (256, 256, 64, 48), (768, 768, 32, 24), (512, 256, 96, 96), (64, 32, 540, 960), (96, 96, 256, 256)]:
    x = torch.randn(1, c, h, w_, device=dev).half().contiguous(memory_format=CL)
    wd = (torch.randn(c, k, 4, 4, device=dev) / (4 * c) ** 0.5).half().contiguous(memory_format=CL)
    wp = parity_weight(wd)

    def cur():
        return cudnn_hacc.deconv_half_acc(x, wd, (1, 1), (2, 2))

    def par():
        return sr_ops.deconv_gather(cudnn_hacc.conv_half_acc(x, wp, None, (1, 1), (1, 1)))

    d = (cur().float() - par().float()).abs().max().item()
    print(f"deconv {c}->{k} {h}x{w_}: cudnn {t(cur):.0f} parity+gather {t(par):.0f} us | maxdiff {d:.4f}", flush=True)
