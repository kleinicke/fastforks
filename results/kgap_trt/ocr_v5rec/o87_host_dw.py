"""O87: host time per call of ocr_levels.depthwise_nhwc vs fvm_conv dwconv on a small (launch-bound) 3x3 map.
usage: o87_host_dw.py"""
import statistics
import time

import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import ocr_levels

torch.manual_seed(0)
x = torch.randn(6, 64, 3, 84, device="cuda").half().contiguous(memory_format=torch.channels_last)
w = (torch.randn(3, 3, 64, device="cuda") * 0.2).half()
b = torch.randn(64, device="cuda").half()


def host(f, n=400):
    for _ in range(50):
        f()
    torch.cuda.synchronize()
    rs = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(n):
            f()
        rs.append((time.perf_counter() - t) / n * 1e6)
        torch.cuda.synchronize()
    return statistics.median(rs)


with torch.inference_mode():
    a = ocr_levels.depthwise_nhwc(x, w, b, (1, 1), 4)
    r = conv_ops.dwconv(x, w, b, [1, 1], [1, 1], 4)
    print("bitwise", torch.equal(a, r))
    for name, f in [
        ("depthwise_nhwc", lambda: ocr_levels.depthwise_nhwc(x, w, b, (1, 1), 4)),
        ("depthwise_nhwc stride (2,1) -> None", lambda: ocr_levels.depthwise_nhwc(x, w, b, (1, 1), 4, stride=(2, 1))),
        ("dwconv", lambda: conv_ops.dwconv(x, w, b, [1, 1], [1, 1], 4)),
        ("empty", lambda: torch.empty(6, 64, 3, 84, dtype=x.dtype, device=x.device, memory_format=torch.channels_last)),
    ]:
        print(f"{name:40s} {host(f):6.2f} us/call")
