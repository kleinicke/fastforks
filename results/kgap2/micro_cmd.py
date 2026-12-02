"""Microbench of the dense-CMDTop pieces at locotrack-s chunk shapes (1536 rows)."""

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate, fp32_accumulate
from fastforks._optimize.conv_ops import lin

dev = "cuda"
B = 1536


def bench(name, fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    print(f"{name:40s} {s.elapsed_time(e) / n * 1e3:8.1f} us")


x = torch.randn(B, 2744, device=dev).half()
w1 = torch.randn(512, 2744, device=dev).half() * 0.02
b1 = torch.randn(512, device=dev).half()
w14 = w1.view(512, 2744, 1, 1).contiguous(memory_format=torch.channels_last)
y1 = torch.randn(B * 2, 64, 4, device=dev).half()
g = torch.rand(64, device=dev).half()
bb = torch.rand(64, device=dev).half()
x2 = torch.randn(B * 2, 256, device=dev).half()
w2 = torch.randn(128, 256, device=dev).half()
b2 = torch.randn(128, device=dev).half()
samples = torch.randn(64, 24 * 49, 64, device=dev).half()
q = torch.randn(64, 56, 64, device=dev).half()
with torch.inference_mode(), fp16_accumulate():
    with fp32_accumulate():
        bench("M1 linear fp32acc", lambda: F.linear(x, w1, b1))
        bench("M2 linear fp32acc", lambda: F.linear(x2, w2, b2))
        bench("bmm fp32acc C64", lambda: torch.bmm(samples, q.transpose(1, 2)))
        bench("bmm fp32acc C64 (q contiguous T)", lambda: torch.bmm(samples, q.transpose(1, 2).contiguous()))
        bench("matmul as one GEMM? (no)", lambda: None)
    bench("M1 linear fp16acc", lambda: F.linear(x, w1, b1))
    bench("M1 lin fused", lambda: lin(x, w14, b1))
    bench("M2 linear fp16acc", lambda: F.linear(x2, w2, b2))
    bench("bmm fp16acc C64", lambda: torch.bmm(samples, q.transpose(1, 2)))
    bench("group_norm fp16", lambda: F.group_norm(y1, 4, g, bb, 1e-5))
    ge = g.repeat_interleave(4)
    be = bb.repeat_interleave(4)
    yv = y1.view(-1, 256)

    def ln():
        z = F.layer_norm(y1.view(-1, 4, 64), (64,), eps=1e-5).view(-1, 256)
        return torch.addcmul(be, z, ge).relu_()

    bench("layer_norm+addcmul+relu", ln)
    bench("layer_norm only", lambda: F.layer_norm(y1.view(-1, 4, 64), (64,), eps=1e-5))
