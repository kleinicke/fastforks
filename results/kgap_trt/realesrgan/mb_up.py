"""Microbench: Real-ESRGAN upsampling (nearest 2x + 3x3 conv + bias + LeakyReLU 0.2, 64 channels).

Current kernels path: cuDNN fp16-accumulate stride-2 transposed conv (`shared.up_deconv` weight) + `sr_ops.bias_activation`
vs the fvm_conv parity 2x2 conv (fp32 accumulate) + `sr_ops.deconv_gather` (interleave + bias + leaky in one pass).
SD2 VAE decoder upconv shapes (512 / 256 channels) appended. Times in us, median of 7 x 20 calls; max error vs a float32 reference.
"""

import torch
import torch.nn.functional as F

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import cudnn_hacc, fvm_conv, sr_ops
from fastforks.shared.up_deconv import parity_weight, up_deconv_weight

dev = torch.device("cuda")
fvm_conv.load(dev)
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


for c, h, w_ in [(64, 128, 128), (64, 256, 256), (64, 512, 512), (64, 1024, 1024), (64, 270, 480),
                 (512, 96, 96), (512, 192, 192), (256, 384, 384), (512, 64, 64), (512, 128, 128), (256, 256, 256)]:
    x = (torch.randn(1, c, h, w_, device=dev) * 0.5).half().contiguous(memory_format=CL)
    w32 = torch.randn(c, c, 3, 3, device=dev) / (9 * c) ** 0.5
    b = (torch.randn(c, device=dev) * 0.1).half()
    wd = up_deconv_weight(w32.half()).contiguous(memory_format=CL)  # as realesrgan prepares it
    wp = parity_weight(up_deconv_weight(w32)).half().contiguous(memory_format=CL)

    def cur():
        return sr_ops.bias_activation(cudnn_hacc.deconv_half_acc(x, wd, (1, 1), (2, 2)), b)

    def new():
        return sr_ops.deconv_gather(conv_fused(x, wp, None, None, (1, 1), (1, 1), 0), b, leaky=True)

    def hpar():
        return sr_ops.deconv_gather(cudnn_hacc.conv_half_acc(x, wp, None, (1, 1), (1, 1)), b, leaky=True)

    ref = F.leaky_relu(F.conv2d(F.interpolate(x.float(), scale_factor=2.0, mode="nearest"), w32.half().float(),
                                b.float(), padding=1), 0.2)
    e = [(f().float() - ref).abs().max().item() for f in (cur, new, hpar)]
    tt = [t(f) for f in (cur, new, hpar)]
    print(f"up {c} {h}x{w_}: cudnn deconv+bias_act {tt[0]:.0f} | fvm parity+gather {tt[1]:.0f} | hacc parity+gather {tt[2]:.0f} us"
          f" | maxerr {e[0]:.4f} {e[1]:.4f} {e[2]:.4f}", flush=True)
