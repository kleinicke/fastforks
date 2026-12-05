"""Microbench: CodeFormer generator `Upsample` (nearest 2x, then 3x3 conv) as one sub-pixel 2x2 conv on the low-res map.

conv3x3(nearest2x(x)) at output pixel (2i + a, 2j + b) only reads x rows i - 1 + a .. i + a (cols likewise), so each of
the four phases is a 2x2 conv of x with the 3x3 taps summed per row / column. One 2x2 conv with padding 1 and 4C output
channels computes all four on the (H + 1) x (W + 1) grid; one strided copy interleaves them. 16 instead of 36 C^2 MACs
per low-res pixel and no upsampled input. Shapes of the 512 x 512 face; times in us, median of 7 x 20 calls.
"""

import torch
import torch.nn.functional as F

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import fvm_conv, sr_ops
from fastforks.shared.up_deconv import parity_weight, up_deconv_weight

dev = torch.device("cuda")
fvm_conv.load(dev)
CL = torch.channels_last
torch.manual_seed(0)

# rows of the 3x3 kernel that fall on each of the 2 input rows, per output phase a: a = 0 -> rows (0), (1, 2); a = 1 -> (0, 1), (2)
_MIX = torch.tensor([[[1, 0, 0], [0, 1, 1]], [[1, 1, 0], [0, 0, 1]]], dtype=torch.float32)  # [a, tap, k]


def subpixel_weight(w: torch.Tensor) -> torch.Tensor:
    """[C, C, 3, 3] -> [4C, C, 2, 2] (phase-major: (a, b) = (0, 0), (0, 1), (1, 0), (1, 1)), summed in fp32."""
    m = _MIX.to(w.device)
    w4 = torch.einsum("aur,bvs,ocrs->abocuv", m, m, w.float())
    return w4.reshape(-1, w.shape[1], 2, 2).half().contiguous(memory_format=CL)


def up_conv(x, w4, b4, c):
    n, _, h, wd = x.shape
    y = conv_fused(x, w4, b4, None, (1, 1), (1, 1), 0)  # [n, 4c, h + 1, w + 1] channels-last
    s = y.stride()  # (.., 1, row, pixel)
    v = y.as_strided((n, h, 2, wd, 2, c), (s[0], s[2], s[2] + 2 * c, s[3], s[3] + c, 1))
    out = torch.empty((n, 2 * h, 2 * wd, c), device=x.device, dtype=x.dtype)
    out.view(n, h, 2, wd, 2, c).copy_(v)
    return out.permute(0, 3, 1, 2)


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


for c, h in [(512, 16), (256, 32), (256, 64), (128, 128), (128, 256)]:
    x = torch.randn(1, c, h, h, device=dev).half().contiguous(memory_format=CL)
    w32 = torch.randn(c, c, 3, 3, device=dev) / (9 * c) ** 0.5
    b = (torch.randn(c, device=dev) * 0.1).half()
    w = w32.half().contiguous(memory_format=CL)
    w4, b4 = subpixel_weight(w32), b.repeat(4)

    def cur():
        return conv_fused(F.interpolate(x, scale_factor=2.0, mode="nearest"), w, b, None, (1, 1), (1, 1), 0)

    ref = F.conv2d(F.interpolate(x.float(), scale_factor=2.0, mode="nearest"), w.float(), b.float(), padding=1)
    e1 = (cur().float() - ref).abs().max().item()
    e2 = (up_conv(x, w4, b4, c).float() - ref).abs().max().item()
    wp = parity_weight(up_deconv_weight(w32)).half().contiguous(memory_format=CL)  # the shared helpers' weight

    def gat():
        return sr_ops.deconv_gather(conv_fused(x, wp, None, None, (1, 1), (1, 1), 0), b)

    e3 = (gat().float() - ref).abs().max().item()
    tc, tn, tg = t(cur), t(lambda: up_conv(x, w4, b4, c)), t(gat)
    tconv = t(lambda: conv_fused(x, w4, b4, None, (1, 1), (1, 1), 0))
    print(f"up {c} {h}->{2 * h}: current {tc:.0f} subpixel {tn:.0f} (conv {tconv:.0f}) parity+deconv_gather {tg:.0f} us"
          f" | maxerr cur {e1:.4f} sub {e2:.4f} gather {e3:.4f} | weights equal {torch.equal(wp, w4)}", flush=True)
