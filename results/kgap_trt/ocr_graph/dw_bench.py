"""NHWC depthwise: ocr_levels.depthwise_nhwc vs fvm_conv dwconv (bit-equality, GPU ms median of 20 after warm-up).
usage: dw_bench.py"""
import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import ocr_levels

dev = torch.device("cuda")
torch.manual_seed(0)
for c, h, w, k, act in [(256, 272, 480, 9, 0), (256, 136, 240, 9, 0), (64, 272, 480, 9, 0), (96, 272, 480, 7, 0),
                        (96, 136, 240, 7, 1), (48, 37, 33, 5, 0), (24, 11, 9, 9, 1), (64, 272, 480, 5, 0), (96, 136, 240, 5, 0)]:
    x = torch.randn(1, c, h, w, device=dev).half().contiguous(memory_format=torch.channels_last)
    wt = (torch.randn(k, k, c, device=dev) * 0.1).half()
    b = torch.randn(c, device=dev).half()
    p = k // 2
    ref = conv_ops.dwconv(x, wt, b, [1, 1], [p, p], act)
    got = ocr_levels.depthwise_nhwc(x, wt, b, (p, p), act)
    eq = torch.equal(ref, got)
    ts = {}
    for name, f in (("fvm", lambda: conv_ops.dwconv(x, wt, b, [1, 1], [p, p], act)),
                    ("new", lambda: ocr_levels.depthwise_nhwc(x, wt, b, (p, p), act))):
        for _ in range(5):
            f()
        e = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(20)]
        for e0, e1 in e:
            e0.record(); f(); e1.record()
        torch.cuda.synchronize()
        ts[name] = sorted(e0.elapsed_time(e1) for e0, e1 in e)[10]
    print(f"C{c} {h}x{w} k{k} act{act}: equal {eq} maxdiff {(ref.float() - got.float()).abs().max().item():.3g} "
          f"fvm {ts['fvm']:.3f} new {ts['new']:.3f} ms")
